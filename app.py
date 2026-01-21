import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import time
import os
import requests
import plotly.express as px
import plotly.graph_objects as go
from bs4 import BeautifulSoup
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service

st.set_page_config(page_title="Smart Grocery Intelligence", layout="wide", page_icon="🛒")

st.markdown("""
<style>
    .stMetric {
        border: 1px solid #e0e0e0;
        padding: 10px;
        border-radius: 5px;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #4CAF50;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

if 'cart' not in st.session_state:
    st.session_state.cart = []

def clean_currency(price_str):
    if pd.isna(price_str): return 0.0
    clean = str(price_str).lower().replace('rs.', '').replace('rs', '').replace('pkr', '').replace(',', '').strip()
    match = re.search(r'(\d+(\.\d+)?)', clean)
    return float(match.group(1)) if match else 0.0

def extract_quantity_strict(text):
    text = str(text).lower()
    match_tissue = re.search(r'(\d+)\s*(?:pulls|sheets|wipes|ply|rolls)', text)
    if match_tissue: return float(match_tissue.group(1)), 'count'
    match_pack = re.search(r'(?:pack of|set of)\s*(\d+)', text)
    if match_pack: return float(match_pack.group(1)), 'count'
    match_pcs = re.search(r'(\d+)\s*(?:pcs|pc|pieces|sachets|bags|tea bags)\b', text)
    if match_pcs: return float(match_pcs.group(1)), 'count'
    match_s = re.search(r'\b(\d+)\s?s\b', text)
    if match_s: return float(match_s.group(1)), 'count'
    match_vol = re.search(r'(\d+(?:\.\d+)?)\s*(l|ltr|liter|liters|ml)', text)
    if match_vol:
        qty = float(match_vol.group(1))
        unit = match_vol.group(2)
        if unit in ['l', 'ltr', 'liter', 'liters']: return qty * 1000, 'vol'
        return qty, 'vol'
    match_mass = re.search(r'(\d+(?:\.\d+)?)\s*(kg|kilogram|g|gm|gram|grams)', text)
    if match_mass:
        qty = float(match_mass.group(1))
        unit = match_mass.group(2)
        if unit in ['kg', 'kilogram']: return qty * 1000, 'mass'
        return qty, 'mass'
    return 1.0, 'unknown'

def create_features(df):
    df = df.copy()
    df['name_clean'] = df['name'].str.lower().str.replace(r'[^a-z0-9\s]', '', regex=True)
    df['brand'] = df['name'].apply(lambda x: str(x).split()[0].title())
    
    qty_data = df['name'].apply(extract_quantity_strict)
    df['quantity'] = [x[0] for x in qty_data]
    df['unit_type'] = [x[1] for x in qty_data]
    
    df = df[df['clean_price'] > 5] 
    
    df['price_per_unit'] = df['clean_price'] / df['quantity']
    
    def get_root_name(text):
        text = re.sub(r'\d+', '', str(text))
        text = re.sub(r'\b(gm|kg|ltr|ml|pcs|pack|bags|sachets|pulls|sheets)\b', '', text)
        words = text.split()[:2]
        return " ".join(words).strip()
    
    df['root_product'] = df['name_clean'].apply(get_root_name)
    df['product_group'] = df['root_product'] + "_" + df['unit_type']
    
    market_stats = df.groupby('product_group')['price_per_unit'].agg(['median', 'std', 'count']).reset_index()
    market_stats.columns = ['product_group', 'group_median_ppu', 'group_std_ppu', 'store_count']
    
    df = pd.merge(df, market_stats, on='product_group', how='left')
    df['group_std_ppu'] = df['group_std_ppu'].fillna(0)
    df['price_ratio'] = df['price_per_unit'] / df['group_median_ppu']
    
    df['z_score'] = df.apply(
        lambda x: (x['price_per_unit'] - x['group_median_ppu']) / x['group_std_ppu'] if x['group_std_ppu'] > 0 else 0, 
        axis=1
    )
    
    df['is_best_deal'] = ((df['z_score'] < -0.5) & (df['store_count'] > 1)).astype(int)
    
    le = LabelEncoder()
    df['store_id'] = le.fit_transform(df['store'].astype(str))
    df['brand_id'] = le.fit_transform(df['brand'].astype(str))
    
    return df

@st.cache_resource
def load_model_and_data():
    if os.path.exists('master_with_features.csv'):
        df = pd.read_csv('master_with_features.csv')
    elif os.path.exists('master.csv'):
        df = pd.read_csv('master.csv')
        df = create_features(df)
        df.to_csv('master_with_features.csv', index=False)
    else:
        return None, None

    if os.path.exists('model_fixed.pkl'):
        with open('model_fixed.pkl', 'rb') as f:
            model = pickle.load(f)
    else:
        train_df = df[df['unit_type'] != 'unknown'].copy()
        clf_cols = ['store_id', 'brand_id', 'clean_price', 'quantity', 'price_per_unit', 'group_median_ppu', 'price_ratio']
        X = train_df[clf_cols].fillna(0)
        y = train_df['is_best_deal']
        model = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=42)
        model.fit(X, y)
        with open('model_fixed.pkl', 'wb') as f:
            pickle.dump(model, f)
            
    return df, model

def get_driver():
    options = Options()
    options.add_argument("--headless") 
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

def scrape_jalalsons_live(query):
    driver = get_driver()
    products = []
    try:
        search_url = f"https://jalalsons.com.pk/?s={query}&post_type=product"
        driver.get(search_url)
        time.sleep(3)
        
        soup = BeautifulSoup(driver.page_source, "html.parser")
        product_divs = soup.select("div.product_content_theme")

        for div in product_divs[:10]:
            try:
                name = div.select_one("p.product_name_theme").get_text(strip=True)
                price = div.select_one("span.price-value").get_text(strip=True)
                products.append({
                    'name': name,
                    'price': f"Rs {price}",
                    'clean_price': clean_currency(price),
                    'store': 'Jalalsons'
                })
            except: continue
    except Exception as e:
        st.error(f"Jalalsons Error: {e}")
    finally:
        driver.quit()
    return products

def scrape_carrefour_live(query):
    driver = get_driver()
    products = []
    try:
        url = f"https://www.carrefour.pk/mafpak/en/search/{query}"
        driver.get(url)
        time.sleep(5)
        
        cards = driver.find_elements(By.CSS_SELECTOR, "div.css-yqd9tx")
        
        for card in cards[:10]:
            try:
                name = card.find_element(By.CSS_SELECTOR, "a[data-testid='product_name']").text.strip()
                price_container = card.find_element(By.CSS_SELECTOR, "div[data-testid='product_price']")
                price = price_container.text.replace('\n', ' ').strip()
                
                products.append({
                    'name': name,
                    'price': price,
                    'clean_price': clean_currency(price),
                    'store': 'Carrefour'
                })
            except: continue
    except Exception as e:
        st.error(f"Carrefour Error: {e}")
    finally:
        driver.quit()
    return products

def scrape_alfatah_live(query):
    driver = get_driver()
    products = []
    try:
        url = f"https://alfatah.pk/search?q={query}&type=product"
        driver.get(url)
        time.sleep(4)
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        product_cards = soup.find_all('div', class_='product-card')
        
        for card in product_cards[:15]:
            try:
                title_tag = card.find('a', class_='product-title-ellipsis')
                name = title_tag.text.strip() if title_tag else "N/A"
                price_tag = card.find('p', class_='product-price')
                price = price_tag.text.strip() if price_tag else "0"
                
                products.append({
                    'name': name,
                    'price': price,
                    'clean_price': clean_currency(price),
                    'store': 'Alfatah'
                })
            except: continue
    except Exception as e:
        st.error(f"Alfatah Error: {e}")
    finally:
        driver.quit()
    return products

def scrape_csd_live(query):
    products = []
    try:
        url = f"https://online.csd.gov.pk/shop/search?search={query}"
        headers = {'User-Agent': 'Mozilla/5.0 ...'}
        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        product_boxes = soup.find_all('div', class_='searchItemBox')
        
        for box in product_boxes:
            try:
                name_div = box.find('div', class_='product_name')
                h3 = name_div.find('h3')
                a_tag = h3.find('a')
                name = a_tag.get('title', '')
                
                price_box = box.find('div', class_='price_box')
                price_span = price_box.find('span', class_='current_price')
                price = price_span.text.strip()
                
                products.append({
                    'name': name,
                    'price': price,
                    'clean_price': clean_currency(price),
                    'store': 'CSD'
                })
            except: continue
    except Exception as e:
        st.error(f"CSD Error: {e}")
    return products

def scrape_grocerapp_live(query):
    driver = get_driver()
    products = []
    try:
        url = f"https://grocerapp.pk/search?q={query}"
        driver.get(url)
        time.sleep(5)
        
        cards = driver.find_elements(By.CSS_SELECTOR, 'div.MuiPaper-root.MuiCard-root')
        
        for card in cards[:10]:
            try:
                name_element = card.find_element(By.CSS_SELECTOR, 'p.MuiTypography-root')
                name = name_element.text.strip()
                price_element = card.find_element(By.CSS_SELECTOR, 'h6.MuiTypography-subtitle2')
                price = price_element.text.strip()
                
                products.append({
                    'name': name,
                    'price': price,
                    'clean_price': clean_currency(price),
                    'store': 'GrocerApp'
                })
            except: continue
    except Exception as e:
        st.error(f"GrocerApp Error: {e}")
    finally:
        driver.quit()
    return products

def main():
    st.sidebar.title("🛒 Smart Navigation")
    view = st.sidebar.radio("Go to", ["Market Dashboard", "Real-Time Scraper", "Shopping Cart", "Market Analytics", "Data Manager"])
    
    df, model = load_model_and_data()
    
    if view == "Market Dashboard":
        st.title("📊 Grocery Market Intelligence")
        
        if df is None:
            st.warning("No data found. Please run the scraper first.")
        else:
            col_search, col_filter = st.columns([3, 1])
            with col_search:
                search_query = st.text_input("Find best deals for (e.g., Tea, Milk):", "Tea")
            
            with col_filter:
                store_filter = st.multiselect("Filter Stores", df['store'].unique(), default=df['store'].unique())
                
            if search_query:
                matches = df[
                    (df['name'].str.lower().str.contains(search_query.lower())) & 
                    (df['store'].isin(store_filter))
                ].copy()
                
                if not matches.empty:
                    clf_cols = ['store_id', 'brand_id', 'clean_price', 'quantity', 'price_per_unit', 'group_median_ppu', 'price_ratio']
                    X_pred = matches[clf_cols].fillna(0)
                    
                    matches['deal_score'] = model.predict_proba(X_pred)[:, 1]
                    matches['savings'] = (matches['group_median_ppu'] * matches['quantity']) - matches['clean_price']
                    
                    st.subheader(f"🌟 Top Recommended Deals ({len(matches)} found)")
                    top_deals = matches.sort_values(by='deal_score', ascending=False).head(3)
                    
                    c1, c2, c3 = st.columns(3)
                    for i, (idx, row) in enumerate(top_deals.iterrows()):
                        with [c1, c2, c3][i]:
                            with st.container(border=True):
                                st.info(f"{row['store']}")
                                st.markdown(f"**{row['name']}**")
                                st.metric("Price", f"Rs. {int(row['clean_price'])}", f"Save Rs. {int(row['savings'])}")
                                st.progress(row['deal_score'], f"AI Confidence: {int(row['deal_score']*100)}%")
                                
                                if st.button("Add to Cart 🛒", key=f"add_{idx}"):
                                    st.session_state.cart.append(row.to_dict())
                                    st.toast(f"Added {row['name']} to cart!")

                    st.markdown("### 📉 Price Comparison")
                    fig = px.bar(matches.sort_values('clean_price').head(15), 
                                 x='clean_price', y='name', color='store', orientation='h',
                                 color_discrete_sequence=px.colors.qualitative.Pastel)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.write("No data matching your filters. Try the **Real-Time Scraper**.")

    elif view == "Real-Time Scraper":
        st.title("⚡ Multi-Store Live Scraper")
        st.markdown("Scrape live prices from multiple vendors simultaneously.")
        
        query = st.text_input("Enter Product Name:", "Sugar")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        results = []
        
        with col1:
            if st.button("Alfatah"):
                with st.spinner("Scraping Alfatah..."):
                    results.extend(scrape_alfatah_live(query))
        with col2:
            if st.button("Carrefour"):
                with st.spinner("Scraping Carrefour..."):
                    results.extend(scrape_carrefour_live(query))
        with col3:
            if st.button("Jalalsons"):
                with st.spinner("Scraping Jalalsons..."):
                    results.extend(scrape_jalalsons_live(query))
        with col4:
            if st.button("CSD"):
                with st.spinner("Fetching CSD..."):
                    results.extend(scrape_csd_live(query))
        with col5:
            if st.button("GrocerApp"):
                with st.spinner("Scraping GrocerApp..."):
                    results.extend(scrape_grocerapp_live(query))
                    
        if results:
            live_df = pd.DataFrame(results)
            st.success(f"Found {len(live_df)} live items!")
            st.dataframe(live_df)
            
            if st.button("💾 Merge to Master Database"):
                if os.path.exists('master.csv'):
                    master = pd.read_csv('master.csv')
                    combined = pd.concat([master, live_df], ignore_index=True)
                else:
                    combined = live_df
                
                combined.drop_duplicates(subset=['name', 'store'], inplace=True)
                combined.to_csv('master.csv', index=False)
                create_features(combined).to_csv('master_with_features.csv', index=False)
                st.toast("Database updated successfully!")
                time.sleep(1)
                st.rerun()

    elif view == "Shopping Cart":
        st.title("🛍️ Your Smart Shopping Cart")
        
        if not st.session_state.cart:
            st.info("Your cart is empty. Go to the Dashboard to add deals!")
        else:
            cart_df = pd.DataFrame(st.session_state.cart)
            
            st.dataframe(cart_df[['name', 'store', 'clean_price', 'savings']], use_container_width=True)
            
            total_cost = cart_df['clean_price'].sum()
            total_savings = cart_df['savings'].sum()
            
            col1, col2 = st.columns(2)
            col1.metric("Total Estimated Bill", f"Rs. {int(total_cost)}")
            col2.metric("Total Estimated Savings", f"Rs. {int(total_savings)}", delta_color="normal")
            
            if st.button("Clear Cart"):
                st.session_state.cart = []
                st.rerun()

    elif view == "Market Analytics":
        st.title("📈 Market Insights & Statistics")
        
        if df is not None:
            c1, c2 = st.columns(2)
            
            with c1:
                st.subheader("Store Price Distribution")
                fig_box = px.box(df, x='store', y='clean_price', color='store', title="Price Ranges by Store")
                st.plotly_chart(fig_box, use_container_width=True)
                
            with c2:
                st.subheader("Product Count by Store")
                store_counts = df['store'].value_counts().reset_index()
                store_counts.columns = ['store', 'count']
                fig_pie = px.pie(store_counts, values='count', names='store', title="Inventory Share")
                st.plotly_chart(fig_pie, use_container_width=True)
            
            st.subheader("High Savings Opportunities")
            high_savings = df[df['z_score'] < -1.0].sort_values('price_ratio')
            st.dataframe(high_savings[['name', 'store', 'clean_price', 'group_median_ppu', 'z_score']].head(10))
        else:
            st.warning("No data available.")

    elif view == "Data Manager":
        st.title("📂 Database Management")
        if df is not None:
            st.write(f"Total Records: {len(df)}")
            st.dataframe(df)
            st.download_button("Download CSV", df.to_csv(index=False), "master_data.csv")
        else:
            st.write("No database found.")

if __name__ == "__main__":
    main()