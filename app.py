
import pickle
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

# ------------------------------------------------
# 1. CITY ENCODING
# ------------------------------------------------

city_mapping = {
    'Shoreline': 0,
    'Seattle': 1,
    'Kent': 2,
    'Bellevue': 3,
    'Redmond': 4,
    'Maple Valley': 5,
    'North Bend': 6,
    'Lake Forest Park': 7,
    'Sammamish': 8,
    'Auburn': 9,
    'Des Moines': 10,
    'Bothell': 11,
    'Federal Way': 12,
    'Kirkland': 13,
    'Issaquah': 14,
    'Woodinville': 15,
    'Normandy Park': 16,
    'Fall City': 17,
    'Renton': 18,
    'Carnation': 19,
    'Snoqualmie': 20,
    'Duvall': 21,
    'Burien': 22,
    'Covington': 23,
    'Inglewood-Finn Hill': 24,
    'Kenmore': 25,
    'Newcastle': 26,
    'Mercer Island': 27,
    'Black Diamond': 28,
    'Ravensdale': 29,
    'Clyde Hill': 30,
    'Algona': 31,
    'Skykomish': 32,
    'Tukwila': 33,
    'Vashon': 34,
    'Yarrow Point': 35,
    'SeaTac': 36,
    'Medina': 37,
    'Enumclaw': 38,
    'Snoqualmie Pass': 39,
    'Pacific': 40,
    'Beaux Arts Village': 41,
    'Preston': 42,
    'Milton': 43
}

# ------------------------------------------------
# 2. LOAD TRAINED MODEL
# ------------------------------------------------

with open("MODEL.pkl", "rb") as f:
    model = pickle.load(f)


# ------------------------------------------------
# 3. HOME PAGE
# ------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html",
        cities=city_mapping.keys()
    )


# ------------------------------------------------
# 4. HOUSE PRICE PREDICTION
# ------------------------------------------------

@app.route("/predict", methods=["POST"])
def prediction():

    try:

        # ----------------------------------------
        # NUMERICAL INPUTS
        # ----------------------------------------

        bedrooms = float(request.form["bedrooms"])
        bathrooms = float(request.form["bathrooms"])
        sqft_living = float(request.form["sqft_living"])
        sqft_lot = float(request.form["sqft_lot"])
        floors = float(request.form["floors"])

        waterfront = int(request.form["waterfront"])
        view = int(request.form["view"])
        condition = int(request.form["condition"])

        sqft_above = float(request.form["sqft_above"])
        sqft_basement = float(request.form["sqft_basement"])

        yr_built = int(request.form["yr_built"])
        yr_renovated = int(request.form["yr_renovated"])

        # ----------------------------------------
        # CATEGORICAL INPUTS
        # ----------------------------------------

        city_name = request.form["city"]

        # Convert city name into encoded value
        city = city_mapping[city_name]

        # HTML sends country as 0
        country = int(request.form["country"])

        # ----------------------------------------
        # EXACT FEATURE ORDER
        # ----------------------------------------

        features = np.array([[
            bedrooms,
            bathrooms,
            sqft_living,
            sqft_lot,
            floors,
            waterfront,
            view,
            condition,
            sqft_above,
            sqft_basement,
            yr_built,
            yr_renovated,
            city,
            country
        ]], dtype=float)

        # ----------------------------------------
        # PREDICTION
        # ----------------------------------------

        prediction_result = model.predict(features)[0]

        formatted_price = f"{prediction_result:,.2f}"

        return render_template(
            "index.html",
            cities=city_mapping.keys(),
            prediction_text=formatted_price,
            selected_city=city_name
        )

    except (ValueError, KeyError) as e:

        return render_template(
            "index.html",
            cities=city_mapping.keys(),
            error_text=f"Invalid input: {str(e)}"
        )

    except Exception as e:

        return render_template(
            "index.html",
            cities=city_mapping.keys(),
            error_text=f"Prediction error: {str(e)}"
        )


# ------------------------------------------------
# 5. RUN APPLICATION
# ------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
