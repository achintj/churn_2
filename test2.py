import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
from datetime import datetime, timedelta
import uuid
import plotly.express as px
import plotly.graph_objects as go
# To use the chatbot, you'll need to install the openai library:
# pip install openai
from openai import OpenAI

# --- Dummy Data Generation ---
def generate_dummy_data(num_customers=100):
    """Generates a Pandas DataFrame with dummy customer data, including a complex journey."""
    products = ['Broadband Plan A', 'TV Package B', 'Mobile Plan C', 'Sports Add-on', 'Movie Bundle']
    countries = ['USA', 'Canada', 'UK', 'Germany', 'France', 'Australia']
    data = {
        'CustomerID': [str(uuid.uuid4())[:8] for _ in range(num_customers)],
        'Name': [f"{first} {last}" for first, last in zip(np.random.choice(['John', 'Jane', 'Peter', 'Mary', 'David', 'Sarah'], size=num_customers), np.random.choice(['S', 'J', 'P', 'M', 'D', 'A'], size=num_customers))],
        'Age': np.random.randint(18, 70, size=num_customers),
        'Gender': np.random.choice(['Male', 'Female'], size=num_customers),
        'Country': np.random.choice(countries, size=num_customers),
        'TenureMonths': np.random.randint(1, 72, size=num_customers),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=num_customers),
        'MonthlyCharges': np.random.uniform(20, 120, size=num_customers).round(2),
        'NumSupportTickets': np.random.randint(0, 5, size=num_customers),
        'LastInteractionDays': np.random.randint(0, 365, size=num_customers),
        'SignUpDate': [datetime.now() - timedelta(days=np.random.randint(30, 2000)) for _ in range(num_customers)],
        'Churn': np.random.choice([0, 1], size=num_customers, p=[0.7, 0.3]),
        'CAC': np.random.uniform(50, 200, size=num_customers).round(2),
        'NPS': np.random.randint(1, 11, size=num_customers)
    }
    df = pd.DataFrame(data)
    
    # Generate complex event history for each customer
    all_journey_events = []
    for index, row in df.iterrows():
        events = []
        # Purchases
        num_purchases = np.random.randint(1, 10)
        df.loc[index, 'ProductStickiness'] = num_purchases
        for _ in range(num_purchases):
            events.append({
                'type': 'Purchase',
                'details': np.random.choice(products),
                'date': row['SignUpDate'] + timedelta(days=np.random.randint(0, row['TenureMonths'] * 30)),
                'price': round(np.random.uniform(10, 80), 2)
            })
        # Support Tickets
        for _ in range(row['NumSupportTickets']):
            events.append({
                'type': 'Support Ticket',
                'details': f"Issue #{_ + 1}",
                'date': row['SignUpDate'] + timedelta(days=np.random.randint(0, row['TenureMonths'] * 30))
            })
        # Website Logins
        for _ in range(np.random.randint(5, 50)):
             events.append({
                'type': 'Login',
                'details': 'Website Login',
                'date': row['SignUpDate'] + timedelta(days=np.random.randint(0, row['TenureMonths'] * 30))
            })
        # Email Opens
        for _ in range(np.random.randint(10, 30)):
             events.append({
                'type': 'Email Open',
                'details': 'Marketing Email',
                'date': row['SignUpDate'] + timedelta(days=np.random.randint(0, row['TenureMonths'] * 30))
            })
        
        all_journey_events.append(sorted(events, key=lambda x: x['date']))

    df['JourneyEvents'] = all_journey_events
    return df

# --- Churn Prediction (Probability Score) ---
def predict_churn_probability(df):
    """Calculates a churn probability score for each customer."""
    df['ChurnProbability'] = 0.0
    df.loc[df['TenureMonths'] < 12, 'ChurnProbability'] += 0.2
    df.loc[df['Contract'] == 'Month-to-month', 'ChurnProbability'] += 0.25
    df.loc[df['NumSupportTickets'] > 3, 'ChurnProbability'] += 0.3
    df.loc[df['LastInteractionDays'] > 180, 'ChurnProbability'] += 0.25
    df.loc[df['NPS'] < 7, 'ChurnProbability'] += 0.15
    df['ChurnProbability'] = df['ChurnProbability'].clip(0, 1)
    return df

# --- Company-Wide Churn Forecast ---
def generate_company_churn_forecast(df):
    """Generates a simple 12-month churn forecast for the whole company, in percentages."""
    current_churn_rate = df['ChurnProbability'].mean() * 100
    forecast = []
    
    for i in range(12):
        month_name = (datetime.now() + timedelta(days=i*30)).strftime('%Y-%m')
        # Fluctuate around the current rate, with a slight upward trend
        forecast_rate = current_churn_rate + (i * 0.05) + np.random.uniform(-0.5, 0.5)
        forecast.append({
            'Month': month_name, 
            'Forecasted Churn Rate (%)': max(0, forecast_rate)
        })
        
    return pd.DataFrame(forecast).set_index('Month')

# --- Recommendations ---
def get_next_best_action(customer_data):
    """Suggests the next best action for a customer."""
    if customer_data['NPS'] < 7 and customer_data['NumSupportTickets'] > 0:
        return "Arrange a follow-up call from a senior support manager."
    if customer_data['ChurnProbability'] > 0.7:
        return "Offer a personalized discount to incentivize a contract renewal."
    if customer_data['LastInteractionDays'] > 120:
        return "Enroll in a 'win-back' email campaign with a special offer."
    return "Monitor customer for any changes in behavior."

# --- Customer Journey Visualization ---
def create_customer_journey_graph(customer_id, df):
    """Creates a visually appealing, hub-and-spoke network graph of the customer's journey."""
    customer_data = df[df['CustomerID'] == customer_id].iloc[0]
    events = pd.DataFrame(customer_data['JourneyEvents'])
    
    net = Network(height='800px', width='100%', bgcolor='#F8F9FA', font_color='#333333', notebook=True, directed=False)
    
    colors = {
        'Customer': '#4285F4', # Google Blue
        'Hub': '#FBBC05',      # Google Yellow
        'Purchase': '#34A853', # Google Green
        'Support': '#EA4335',  # Google Red
        'Engagement': '#70757a',# Google Grey
        'Churn': '#000000'
    }

    net.add_node(customer_id, label=f"Customer\n{customer_id}", color=colors['Customer'], size=30)

    purchases = events[events['type'] == 'Purchase']
    if not purchases.empty:
        hub_id = f"hub_purchase_{customer_id}"
        net.add_node(hub_id, label='Purchases', color=colors['Hub'], size=20)
        net.add_edge(customer_id, hub_id, value=len(purchases))
        for item, group in purchases.groupby('details'):
            item_id = f"item_{item}"
            count = len(group)
            net.add_node(item_id, label=item, title=f"Purchased {count} time(s)", color=colors['Purchase'], size=15)
            net.add_edge(hub_id, item_id, value=count)

    support_tickets = events[events['type'] == 'Support Ticket']
    if not support_tickets.empty:
        hub_id = f"hub_support_{customer_id}"
        net.add_node(hub_id, label='Support', title=f"{len(support_tickets)} tickets", color=colors['Support'], size=20)
        net.add_edge(customer_id, hub_id, value=len(support_tickets))

    logins, emails = events[events['type'] == 'Login'], events[events['type'] == 'Email Open']
    if not (logins.empty and emails.empty):
        hub_id = f"hub_engagement_{customer_id}"
        title = f"{len(logins)} Logins\n{len(emails)} Emails Opened"
        net.add_node(hub_id, label='Engagement', title=title, color=colors['Engagement'], size=20)
        net.add_edge(customer_id, hub_id, value=len(logins) + len(emails))

    if customer_data['ChurnProbability'] > 0.5:
        label = f"Churn Risk\n{customer_data['ChurnProbability']:.0%}"
        net.add_node('ChurnNode', label=label, title=label, color=colors['Churn'], size=25, shape='star')
        net.add_edge(customer_id, 'ChurnNode', value=customer_data['ChurnProbability']*10)

    net.set_options("""
    var options = { "physics": { "barnesHut": { "gravitationalConstant": -8000, "centralGravity": 0.3, "springLength": 95, "springConstant": 0.04, "damping": 0.09, "avoidOverlap": 0.1 }, "maxVelocity": 50, "minVelocity": 0.1, "solver": "barnesHut", "stabilization": { "enabled": true, "iterations": 1000, "fit": true } }, "interaction":{ "dragNodes":true, "dragView": true, "hideEdgesOnDrag": false, "hideNodesOnDrag": false } }
    """)
    return net.generate_html()
# --- Analytics Functions ---
def get_clv_prediction(customer_data):
    """Predicts the Customer Lifetime Value (CLV)."""
    avg_monthly_profit = customer_data['MonthlyCharges'] * 0.2
    predicted_months = (1 / customer_data['ChurnProbability']) if customer_data['ChurnProbability'] > 0 else 72
    return avg_monthly_profit * min(predicted_months, 72)

def get_top_churn_factors(customer_data):
    """Identifies the top factors contributing to a customer's churn risk."""
    factors = {}
    if customer_data['TenureMonths'] < 12:
        factors['Short Tenure'] = 0.2
    if customer_data['Contract'] == 'Month-to-month':
        factors['Month-to-Month Contract'] = 0.25
    if customer_data['NumSupportTickets'] > 3:
        factors['High Support Tickets'] = 0.3
    if customer_data['LastInteractionDays'] > 180:
        factors['Low Recent Interaction'] = 0.25
    if customer_data['NPS'] < 7:
        factors['Low NPS'] = 0.15
    return sorted(factors.items(), key=lambda item: item[1], reverse=True)

def customer_segmentation(df):
    """Segments customers based on tenure and churn probability."""
    conditions = [
        (df['ChurnProbability'] < 0.2) & (df['TenureMonths'] > 24),
        (df['ChurnProbability'] < 0.4) & (df['TenureMonths'] > 12),
        (df['ChurnProbability'] > 0.6),
        (df['Churn'] == 1)
    ]
    choices = ['Champions', 'Loyal', 'At Risk', 'Lost']
    df['Segment'] = np.select(conditions, choices, default='Needs Attention')
    return df

def get_health_score(customer_data):
    """Calculates a customer health score."""
    score = 100
    score -= customer_data['ChurnProbability'] * 50
    if customer_data['Contract'] == 'Month-to-month':
        score -= 10
    if customer_data['NumSupportTickets'] > 2:
        score -= 15
    return max(0, score)

def create_cohort_analysis(df):
    """Creates a cohort analysis heatmap."""
    df_copy = df.copy()
    df_copy['CohortMonth'] = df_copy['SignUpDate'].dt.to_period('M')
    
    # Simulate monthly activity for cohort analysis
    active_users = []
    for index, row in df_copy.iterrows():
        # Assume user is active for their entire tenure unless they churned
        active_months = int(row['TenureMonths'])
        if row['Churn'] == 1:
            # If churned, they were active up to their tenure month
            active_months = int(row['TenureMonths'])
        else:
            # If not churned, they are active up to the current period
            active_months = (pd.Timestamp(datetime.now()).to_period('M') - row['CohortMonth']).n

        for i in range(active_months + 1):
            active_users.append({
                'CohortMonth': row['CohortMonth'],
                'CustomerID': row['CustomerID'],
                'TenurePeriod': i
            })
    
    if not active_users:
        return go.Figure()

    active_df = pd.DataFrame(active_users)
    
    # Count unique customers for each cohort and tenure period
    cohort_data = active_df.groupby(['CohortMonth', 'TenurePeriod'])['CustomerID'].nunique().reset_index()
    cohort_counts = cohort_data.pivot_table(index='CohortMonth', columns='TenurePeriod', values='CustomerID')
    
    cohort_sizes = cohort_counts.iloc[:, 0]
    retention_matrix = cohort_counts.divide(cohort_sizes, axis=0)
    
    fig = go.Figure(data=go.Heatmap(
                   z=retention_matrix.values * 100,
                   x=retention_matrix.columns,
                   y=retention_matrix.index.strftime('%Y-%m'),
                   colorscale='Blues',
                   text=retention_matrix.values,
                   texttemplate="%{z:.0f}%",
                   textfont={"size":8}))
    fig.update_layout(title='Customer Retention by Cohort (%)',
                      xaxis_title="Months Since Signup",
                      yaxis_title="Signup Cohort")
    return fig


def create_engagement_timeline(customer_data):
    """Creates a timeline of customer engagement."""
    events = pd.DataFrame(customer_data['JourneyEvents'])
    events['date'] = pd.to_datetime(events['date'])
    events['month'] = events['date'].dt.to_period('M')
    
    monthly_engagement = events.groupby('month').size().reset_index(name='engagement_score')
    monthly_engagement['month'] = monthly_engagement['month'].astype(str)
    
    fig = px.line(monthly_engagement, x='month', y='engagement_score', title='Engagement Score Over Time')
    return fig

def ask_chatbot(customer_data, question):
    """Generates a response from the chatbot based on customer data."""
    # This is a placeholder for the actual OpenAI API call.
    # To use this, you would need to have an OpenAI API key.
    client = OpenAI(api_key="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")

    # Format the customer data for the prompt
    prompt_data = f"""
    Customer Profile:
    - Name: {customer_data['Name']}
    - Age: {customer_data['Age']}
    - Country: {customer_data['Country']}
    - Tenure: {customer_data['TenureMonths']} months
    - Contract: {customer_data['Contract']}
    - Monthly Charges: ${customer_data['MonthlyCharges']:.2f}
    - Churn Risk: {customer_data['ChurnProbability']:.0%}
    - NPS: {customer_data['NPS']}
    - Health Score: {get_health_score(customer_data):.0f}/100
    - Top Churn Factors: {', '.join([f[0] for f in get_top_churn_factors(customer_data)])}
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant for a customer success manager. Answer questions based on the provided customer profile."},
            {"role": "user", "content": f"Here is the customer's data:\n{prompt_data}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content

    # # Simulated response for the demo
    # if "summarize" in question.lower():
    #     return f"{customer_data['Name']} is a customer with a churn risk of {customer_data['ChurnProbability']:.0%}. The main risk factors are {', '.join([f[0] for f in get_top_churn_factors(customer_data)])}. I would recommend focusing on the 'Next Best Action' to mitigate this risk."
    # else:
    #     return "I can answer questions like 'Summarize this customer's risk' or 'What are the main issues?'"

# --- Streamlit App ---
st.set_page_config(layout="wide", page_title="Churn Prediction Dashboard")

# --- Custom CSS for Cards and Layout ---
st.markdown("""
<style>
    /* Main App background */
    .stApp {
        background-color: #F8F9FA;
    }
    /* Main Title */
    h1 {
        color: #202124;
        font-weight: 700;
    }
    /* Subheaders */
    h2, h3 {
        color: #202124;
        border-bottom: 2px solid #E8EAED;
        padding-bottom: 0.3rem;
    }
    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DADCE0;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    /* Expander styling */
    .st-emotion-cache-p5msec {
        border: 1px solid #DADCE0 !important;
        border-radius: 12px !important;
        background-color: #FFFFFF !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
    }
    .st-emotion-cache-p5msec:hover {
        box-shadow: 0 4px 6px rgba(32,33,36,0.1) !important;
        border-color: #9AA0A6 !important;
    }
    .st-emotion-cache-1h9usn1 { /* Expander header */
        font-size: 1.1em;
        font-weight: 600;
        color: #202124;
    }
    .card-in-expander {
        display: flex;
        align-items: center;
        width: 100%;
        margin-bottom: 1rem;
    }
    .card-in-expander img {
        width: 60px;
        height: 60px;
        border-radius: 50%;
        margin-right: 1rem;
        border: 2px solid #E8EAED;
    }
    .infographic-container {
        display: flex;
        justify-content: space-around;
        margin-top: 1rem;
    }
    .infographic-step {
        text-align: center;
        max-width: 150px;
    }
    .infographic-step .icon {
        font-size: 2.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("Customer Churn Prediction Dashboard")

# --- Generate Data and Forecast only once ---
if 'df' not in st.session_state:
    st.session_state.df = generate_dummy_data()
    st.session_state.df = predict_churn_probability(st.session_state.df)
    st.session_state.df = customer_segmentation(st.session_state.df)
    st.session_state.company_forecast_df = generate_company_churn_forecast(st.session_state.df)

df = st.session_state.df
company_forecast_df = st.session_state.company_forecast_df

# --- Main Layout ---
col1, col2 = st.columns((2, 3))

with col1:
    st.header("Churn Insights")
    
    # Key Metrics
    m1, m2, m3, m4 = st.columns(4)
    at_risk_df = df[df['ChurnProbability'] > 0.5]
    revenue_churn_rate = at_risk_df['MonthlyCharges'].sum() / df['MonthlyCharges'].sum()
    at_risk_count = at_risk_df.shape[0]
    avg_lifetime = df['TenureMonths'].mean()
    revenue_at_risk = at_risk_df['MonthlyCharges'].sum()

    m1.metric(label="Revenue Churn", value=f"{revenue_churn_rate:.1%}")
    m2.metric(label="At Risk", value=at_risk_count)
    m3.metric(label="Avg. Lifetime", value=f"{avg_lifetime:.1f} mo")
    m4.metric(label="Revenue At Risk", value=f"${revenue_at_risk:,.0f}")

    # What-If Scenario
    st.subheader("What-If Scenario")
    reduction_slider = st.slider("Reduce churn risk for 'At Risk' customers by:", 0, 100, 15)
    potential_revenue_saved = revenue_at_risk * (reduction_slider / 100)
    st.success(f"Potential monthly revenue saved: **${potential_revenue_saved:,.2f}**")

    # Analytics Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Financial", "Behavioral", "Cohort Analysis"])
    with tab1:
        st.subheader("Customer Segmentation")
        segment_counts = df['Segment'].value_counts()
        fig = px.pie(segment_counts, values=segment_counts.values, names=segment_counts.index, hole=.3)
        fig.update_traces(textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Geospatial Churn Risk")
        country_churn = df.groupby('Country')['ChurnProbability'].mean().reset_index()
        fig_map = px.choropleth(country_churn, locations="Country", 
                            locationmode='country names', color="ChurnProbability",
                            hover_name="Country", 
                            color_continuous_scale=px.colors.sequential.YlOrRd,
                            projection='natural earth')
        st.plotly_chart(fig_map, use_container_width=True)
    with tab2:
        st.subheader("Revenue at Risk by Segment")
        revenue_by_segment = df[df['ChurnProbability'] > 0.5].groupby('Segment')['MonthlyCharges'].sum()
        st.bar_chart(revenue_by_segment)

    with tab3:
        st.subheader("NPS vs. Churn Risk")
        fig_nps = px.scatter(df, x='NPS', y='ChurnProbability', title='NPS vs. Churn Probability')
        st.plotly_chart(fig_nps, use_container_width=True)

        st.subheader("Product Stickiness vs. Churn")
        fig_stickiness = px.scatter(df, x='ProductStickiness', y='ChurnProbability', title='Product Stickiness vs. Churn Probability')
        st.plotly_chart(fig_stickiness, use_container_width=True)

    with tab4:
        st.plotly_chart(create_cohort_analysis(df), use_container_width=True)

    # Top 10 Churning Customers
    st.subheader("Top 10 At-Risk Customers")
    top_churners = df.sort_values(by='ChurnProbability', ascending=False).head(10)
    
    for i, (index, customer) in enumerate(top_churners.iterrows()):
        expander_label = f"{customer['Name']} (Risk: {customer['ChurnProbability']:.0%})"
        with st.expander(expander_label):
            avatar_url = f"https://i.pravatar.cc/80?u={customer['CustomerID']}"
            c1, c2 = st.columns([1, 3])
            with c1:
                st.markdown(f'<img src="{avatar_url}" class="card-in-expander">', unsafe_allow_html=True)
            with c2:
                health_score = get_health_score(customer)
                st.metric(label="Customer Health Score", value=f"{health_score:.0f}/100")

            st.write("**Purchase History:**")
            purchase_history = pd.DataFrame(customer['JourneyEvents'])
            purchase_history = purchase_history[purchase_history['type'] == 'Purchase']
            st.dataframe(purchase_history[['date', 'details']])

    # Data Export
    st.download_button(
        label="Download At-Risk Customers CSV",
        data=top_churners.to_csv(index=False),
        file_name='at_risk_customers.csv',
        mime='text/csv',
    )


with col2:
    st.header("Customer Journey Explorer")
    
    # Create a formatted list for the selectbox
    df['DisplayOption'] = df.apply(
        lambda row: f"{row['CustomerID']} - {row['Name']} (Risk: {row['ChurnProbability']:.0%})", 
        axis=1
    )
    
    # Sort the dataframe for the selectbox
    sorted_df_for_selectbox = df.sort_values('ChurnProbability', ascending=False)
    
    selected_option = st.selectbox("Select a Customer:", sorted_df_for_selectbox['DisplayOption'])
    
    if selected_option:
        # Extract the CustomerID from the selected option string
        customer_id = selected_option.split(' ')[0]
        customer_data = df[df['CustomerID'] == customer_id].iloc[0]
        
        # Next Best Action
        st.subheader("Next Best Action")
        st.info(get_next_best_action(customer_data))

        # Peer Group Benchmarking
        st.subheader("Peer Group Benchmarking")
        segment_avg_monthly = df[df['Segment'] == customer_data['Segment']]['MonthlyCharges'].mean()
        segment_avg_tenure = df[df['Segment'] == customer_data['Segment']]['TenureMonths'].mean()
        
        bench_col1, bench_col2 = st.columns(2)
        with bench_col1:
            st.metric(label=f"Monthly Charges vs. '{customer_data['Segment']}' Avg.", 
                      value=f"${customer_data['MonthlyCharges']:.2f}", 
                      delta=f"${customer_data['MonthlyCharges'] - segment_avg_monthly:.2f}")
        with bench_col2:
            st.metric(label=f"Tenure vs. '{customer_data['Segment']}' Avg.",
                      value=f"{customer_data['TenureMonths']} mo",
                      delta=f"{customer_data['TenureMonths'] - segment_avg_tenure:.1f} mo")

        # Journey Visualization Tabs
        journey_tab1, journey_tab2 = st.tabs(["Journey Graph", "Event Timeline"])
        with journey_tab1:
            html = create_customer_journey_graph(customer_id, df)
            components.html(html, height=800, scrolling=True)
        with journey_tab2:
            st.plotly_chart(create_engagement_timeline(customer_data), use_container_width=True)
        
        st.subheader("Deeper Analysis")
        # Purchase Analysis
        st.write("**Purchase Analysis**")
        purchase_events = pd.DataFrame([e for e in customer_data['JourneyEvents'] if e['type'] == 'Purchase'])
        if not purchase_events.empty:
            spending_by_product = purchase_events.groupby('details')['price'].sum()
            st.bar_chart(spending_by_product)
        else:
            st.write("No purchase history available.")

        # Support & Communication History
        analysis_col1, analysis_col2 = st.columns(2)
        with analysis_col1:
            st.write("**Support Summary**")
            st.metric(label="Total Support Tickets", value=customer_data['NumSupportTickets'])
            st.metric(label="Avg. Resolution Time (Simulated)", value=f"{np.random.uniform(1, 48):.1f} hours")
        with analysis_col2:
            st.write("**Communication Log**")
            email_events = pd.DataFrame([e for e in customer_data['JourneyEvents'] if e['type'] == 'Email Open'])
            if not email_events.empty:
                st.dataframe(email_events[['date', 'details']].tail(5))
            else:
                st.write("No recent email interactions.")
        
        st.subheader("Our Prediction Algorithm")
        st.markdown("""
        <div class="infographic-container">
            <div class="infographic-step">
                <div class="icon">📥</div>
                <h5>Data Ingestion</h5>
                <p>We gather data from multiple sources: demographics, contract details, support history, and website interactions.</p>
            </div>
            <div class="infographic-step">
                <div class="icon">⚙️</div>
                <h5>Feature Engineering</h5>
                <p>Key indicators are calculated, such as Customer Health Score, NPS, and Product Stickiness.</p>
            </div>
            <div class="infographic-step">
                <div class="icon">🧠</div>
                <h5>Risk Scoring Model</h5>
                <p>Our model analyzes these features to generate a precise Churn Probability score for each customer.</p>
            </div>
            <div class="infographic-step">
                <div class="icon">💡</div>
                <h5>Actionable Insights</h5>
                <p>The model outputs a "Next Best Action" and identifies key risk factors, empowering proactive retention strategies.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Chatbot Assistant")
        user_question = st.text_input("Ask a question about this customer:")
        if user_question:
            response = ask_chatbot(customer_data, user_question)
            st.markdown(response)

