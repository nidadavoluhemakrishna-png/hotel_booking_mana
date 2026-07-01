import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# Load preprocessor
with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

# Load trained ANN model
model = load_model("model.keras")

st.set_page_config(page_title="Hotel Booking Cancellation Prediction")

st.title("🏨 Hotel Booking Cancellation Prediction")
st.write("Enter booking details below.")

hotel = st.selectbox("Hotel", ["Resort Hotel", "City Hotel"])

lead_time = st.number_input("Lead Time", 0, 800, 100)

arrival_date_year = st.selectbox("Arrival Year", [2015, 2016, 2017])

arrival_date_month = st.selectbox(
    "Arrival Month",
    ["January","February","March","April","May","June",
     "July","August","September","October","November","December"]
)

arrival_date_week_number = st.number_input("Arrival Week Number",1,53,27)

arrival_date_day_of_month = st.number_input("Arrival Day",1,31,15)

stays_in_weekend_nights = st.number_input("Weekend Nights",0,10,1)

stays_in_week_nights = st.number_input("Week Nights",0,20,2)

adults = st.number_input("Adults",1,10,2)

children = st.number_input("Children",0,10,0)

babies = st.number_input("Babies",0,5,0)

meal = st.selectbox("Meal",
["BB","HB","FB","SC","Undefined"])

country = st.text_input("Country","PRT")

market_segment = st.selectbox(
"Market Segment",
["Online TA","Offline TA/TO","Direct","Corporate","Groups","Complementary","Aviation"]
)

distribution_channel = st.selectbox(
"Distribution Channel",
["TA/TO","Direct","Corporate","GDS"]
)

is_repeated_guest = st.selectbox(
"Repeated Guest",
[0,1]
)

previous_cancellations = st.number_input(
"Previous Cancellations",
0,20,0
)

previous_bookings_not_canceled = st.number_input(
"Previous Bookings Not Cancelled",
0,50,0
)

reserved_room_type = st.selectbox(
"Reserved Room Type",
["A","B","C","D","E","F","G","H","L","P"]
)

assigned_room_type = st.selectbox(
"Assigned Room Type",
["A","B","C","D","E","F","G","H","L","P"]
)

booking_changes = st.number_input(
"Booking Changes",
0,20,0
)

deposit_type = st.selectbox(
"Deposit Type",
["No Deposit","Refundable","Non Refund"]
)

agent = st.number_input("Agent",0,600,0)

company = st.number_input("Company",0,600,0)

days_in_waiting_list = st.number_input(
"Days In Waiting List",
0,400,0
)

customer_type = st.selectbox(
"Customer Type",
["Transient","Contract","Transient-Party","Group"]
)

adr = st.number_input("ADR",0.0,1000.0,100.0)

required_car_parking_spaces = st.number_input(
"Required Car Parking Spaces",
0,10,0
)

total_of_special_requests = st.number_input(
"Special Requests",
0,10,0
)

if st.button("Predict"):

    input_df = pd.DataFrame({
        "hotel":[hotel],
        "lead_time":[lead_time],
        "arrival_date_year":[arrival_date_year],
        "arrival_date_month":[arrival_date_month],
        "arrival_date_week_number":[arrival_date_week_number],
        "arrival_date_day_of_month":[arrival_date_day_of_month],
        "stays_in_weekend_nights":[stays_in_weekend_nights],
        "stays_in_week_nights":[stays_in_week_nights],
        "adults":[adults],
        "children":[children],
        "babies":[babies],
        "meal":[meal],
        "country":[country],
        "market_segment":[market_segment],
        "distribution_channel":[distribution_channel],
        "is_repeated_guest":[is_repeated_guest],
        "previous_cancellations":[previous_cancellations],
        "previous_bookings_not_canceled":[previous_bookings_not_canceled],
        "reserved_room_type":[reserved_room_type],
        "assigned_room_type":[assigned_room_type],
        "booking_changes":[booking_changes],
        "deposit_type":[deposit_type],
        "agent":[agent],
        "company":[company],
        "days_in_waiting_list":[days_in_waiting_list],
        "customer_type":[customer_type],
        "adr":[adr],
        "required_car_parking_spaces":[required_car_parking_spaces],
        "total_of_special_requests":[total_of_special_requests]
    })

    try:
        X = preprocessor.transform(input_df)

        prediction = model.predict(X, verbose=0)

        probability = prediction[0][0]

        if probability >= 0.5:
            st.error(f"❌ Booking will be Cancelled\n\nProbability : {probability:.2%}")
        else:
            st.success(f"✅ Booking will NOT be Cancelled\n\nProbability : {(1-probability):.2%}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")