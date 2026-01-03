# Thêm các thư viện cần thiết
import gzip
import os
import pickle
import shutil
import uuid
from datetime import date, timedelta

import pandas as pd
import requests
import xgboost as xgb
from airflow.decorators import dag, task
from minio import Minio
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text

# Cấu hình kết nối Postgres
DB_URL = "postgresql+psycopg2://airflow:airflow@airflow-postgres:5432/airflow"
engine = create_engine(DB_URL)

# Cấu hình kết nối MinIO
MINIO_ENDPOINT = "minio:9000"
MINIO_ACCESS_KEY = "airflow-minio"
MINIO_SECRET_KEY = "airflow-minio"
BUCKET_MODELS = "models"

client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

COLUMNS = {
    "id": "REAL",
    "listing_url": "TEXT",
    "last_scraped": "DATE",
    "name": "TEXT",
    "description": "TEXT",
    "picture_url": "TEXT",
    "host_since": "DATE",
    "latitude": "REAL",
    "longitude": "REAL",
    "room_type": "TEXT",
    "accommodates": "REAL",
    "bathrooms": "REAL",
    "bedrooms": "REAL",
    "beds": "REAL",
    "price": "TEXT",
    "minimum_nights": "REAL",
    "maximum_nights": "REAL",
    "number_of_reviews": "REAL",
    "first_review": "DATE",
    "last_review": "DATE",
}

TRAIN_COLUMNS = [
    "host_since",
    "room_type",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "price",
    "minimum_nights",
    "maximum_nights",
    "number_of_reviews",
    "first_review",
    "last_review",
    "country",
    "region",
    "city",
]

INFO_URL = "https://insideairbnb.com/page-data/sq/d/3008393846.json"


@dag(
    schedule=None,
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
)
def etl_airbnb_ml():
    # Task khởi tạo Postgres và MinIO
    @task
    def init_db():
        if not client.bucket_exists(BUCKET_MODELS):
            client.make_bucket(BUCKET_MODELS)
        os.makedirs("/tmp/airbnb", exist_ok=True)
        with engine.begin() as conn:
            conn.execute(text("CREATE SCHEMA IF NOT EXISTS airbnb;"))
            conn.execute(
                text("""
                CREATE TABLE IF NOT EXISTS airbnb.scrape_history (
                    scrape_id TEXT PRIMARY KEY,
                    country TEXT,
                    region TEXT,
                    city TEXT,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            )
            conn.execute(
                text(f"""
                CREATE TABLE IF NOT EXISTS airbnb.listings (
                    {", ".join([f"{col} {dtype}" for col, dtype in COLUMNS.items()])},
                    country TEXT,
                    region TEXT,
                    city TEXT
                );
            """)
            )
            conn.execute(
                text("""
                CREATE INDEX IF NOT EXISTS idx_listings_id_date ON airbnb.listings (id, last_scraped DESC);
            """)
            )
            conn.execute(
                text("""
                CREATE INDEX IF NOT EXISTS idx_listings_last_scraped ON airbnb.listings (last_scraped DESC);
            """)
            )
            conn.execute(
                text("""
                CREATE INDEX IF NOT EXISTS idx_listings_country_region_city ON airbnb.listings (country, region, city);
            """)
            )
            conn.execute(
                text("""
                CREATE INDEX IF NOT EXISTS idx_scrape_history_scrape_id ON airbnb.scrape_history (scrape_id);
            """)
            )
        print("Task đã xong.")

    # Task lấy thông tin datasets
    @task
    def fetch_info():
        response = requests.get(INFO_URL)
        response.raise_for_status()
        datasets = response.json()["data"]["allData"]["datasets"]
        print("Task đã xong.")
        return datasets

    # Task crawl dữ liệu và load vào Postgres
    @task
    def crawl_data(datasets):
        # Lấy tất cả scrapeID đã tồn tại từ database lúc đầu
        with engine.begin() as conn:
            existing_ids = set(
                row[0]
                for row in conn.execute(
                    text("SELECT scrape_id FROM airbnb.scrape_history")
                ).fetchall()
            )

        new_records = []

        # Duyệt từng bản ghi của datasets
        for info in datasets:
            scrape_id = info.get("scrapeID")
            if not scrape_id or scrape_id in existing_ids:
                continue

            region = info.get("region") or ""
            city = info.get("city") or ""
            country = info.get("country") or ""

            if not region:
                continue

            # Thêm vào danh sách để insert batch
            new_records.append(
                {
                    "sid": scrape_id,
                    "country": country,
                    "region": region,
                    "city": city,
                }
            )
            existing_ids.add(scrape_id)

            publish_date = info["publishDate"]
            data_root = info["dataRoot"]

            # Tải file listings.csv.gz
            file = "listings.csv.gz"
            url = f"{data_root}{publish_date}/data/{file}"

            # Retry tối đa 5 lần
            r = None
            for _ in range(5):
                r = requests.get(url, stream=True)
                if r.status_code == 200:
                    break
            if not r or r.status_code != 200:
                print(f"Không tải được file: {url}, skip file")
            else:
                tmp_filename = f"{uuid.uuid4()}_{file}"
                tmp_path = f"/tmp/airbnb/{tmp_filename}"

                # Lưu file tạm
                with open(tmp_path, "wb") as f:
                    shutil.copyfileobj(r.raw, f)

                try:
                    # Giải nén file csv
                    out_path = tmp_path.replace(".gz", "")
                    with gzip.open(tmp_path, "rb") as f_in:
                        with open(out_path, "wb") as f_out:
                            shutil.copyfileobj(f_in, f_out)

                    # Đọc file csv theo chunks và đẩy vào database
                    for chunk in pd.read_csv(
                        out_path, usecols=list(COLUMNS.keys()), chunksize=20000
                    ):
                        chunk["country"] = country
                        chunk["region"] = region
                        chunk["city"] = city

                        chunk.to_sql(
                            "listings",
                            engine,
                            schema="airbnb",
                            if_exists="append",
                            index=False,
                        )

                    os.remove(out_path)

                finally:
                    # Xóa file tạm
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            print(
                f"Xử lý dataset: {country}, {region}, {city}, {publish_date} hoàn tất."
            )

        # Thêm các scrape_id mới vào bảng scrape_history
        if new_records:
            with engine.begin() as conn:
                conn.execute(
                    text("""
                        INSERT INTO airbnb.scrape_history (scrape_id, country, region, city)
                        VALUES (:sid, :country, :region, :city)
                        ON CONFLICT (scrape_id) DO NOTHING;
                    """),
                    new_records,
                )

        print("Task đã xong.")

    @task
    def train_model():
        # Tính ngày bắt đầu: 6 tháng trước từ tháng hiện tại
        today = date.today()
        current_month = today.month
        current_year = today.year

        # Tính tháng bắt đầu (6 tháng trước)
        start_month = current_month - 6
        start_year = current_year
        if start_month <= 0:
            start_month += 12
            start_year -= 1

        start_date = date(start_year, start_month, 1)
        # Ngày kết thúc là ngày 1 tháng sau tháng hiện tại
        end_month = current_month + 1
        end_year = current_year
        if end_month > 12:
            end_month -= 12
            end_year += 1
        end_date = date(end_year, end_month, 1)

        # Lấy dữ liệu mới nhất từ 6 tháng gần nhất
        query = f"""
            SELECT {", ".join(TRAIN_COLUMNS)}
            FROM (
                SELECT l.*,
                    ROW_NUMBER() OVER (
                        PARTITION BY id
                        ORDER BY last_scraped DESC
                    ) AS rn
                FROM airbnb.listings l
                WHERE l.last_scraped >= DATE '{start_date.strftime("%Y-%m-%d")}'
                AND l.last_scraped < DATE '{end_date.strftime("%Y-%m-%d")}'
            ) x
            WHERE rn = 1;
        """
        df = pd.read_sql_query(query, engine)

        # Loại bỏ các bản ghi thiếu và xử lý dữ liệu
        df.dropna(
            subset=["price", "host_since", "first_review", "last_review"], inplace=True
        )
        df["bedrooms"].fillna(0, inplace=True)
        df["bathrooms"].fillna(0, inplace=True)
        df["beds"].fillna(0, inplace=True)
        date_columns = ["host_since", "first_review", "last_review"]

        for col in date_columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df[col] = (df[col] - df[col].min()).dt.days

        # Xử lý cột price
        df["price"] = (
            df["price"].str.replace("$", "").str.replace(",", "").astype("float")
        )
        Q1 = df["price"].quantile(0.25)
        Q3 = df["price"].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df["price"] >= lower_bound) & (df["price"] <= upper_bound)]

        # Tạo cột mean_num_nights và loại bỏ cột minimum_nights, maximum_nights
        df["mean_num_nights"] = (df["minimum_nights"] + df["maximum_nights"]) / 2
        df.drop(["minimum_nights", "maximum_nights"], axis=1, inplace=True)

        # Tách biến mục tiêu và biến đầu vào
        y = df["price"]
        X = df.drop(["price"], axis=1)

        # Chia dữ liệu thành tập huấn luyện và tập kiểm tra
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, shuffle=True, random_state=42
        )

        # Các cột dữ liệu số và dữ liệu phân loại
        numerical_columns = [
            "host_since",
            "first_review",
            "last_review",
            "accommodates",
            "bathrooms",
            "bedrooms",
            "beds",
            "number_of_reviews",
            "mean_num_nights",
        ]
        categorical_columns = [
            "room_type",
            "country",
            "region",
            "city",
        ]

        # Xây dựng pipeline tiền xử lý
        numerical_transformer = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, numerical_columns),
                ("cat", categorical_transformer, categorical_columns),
            ]
        )
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Huấn luyện model XGBoost với hyperparameters đã tối ưu
        xboost = xgb.XGBRegressor(
            n_estimators=1022,
            max_depth=18,
            learning_rate=0.11214298095296928,
            reg_alpha=0.5130108280848418,
            reg_lambda=0.48967586256608,
            colsample_bytree=0.7915343877734657,
            gamma=2.163574444181539,
            min_child_weight=5,
            subsample=0.8082750065605024,
        )

        xboost.fit(X_train_processed, y_train)

        # Đánh giá model trên tập kiểm tra
        y_pred_xgb = xboost.predict(X_test_processed)
        mae_xgb_test = mean_absolute_error(y_test, y_pred_xgb)
        rmse_xgb_test = root_mean_squared_error(y_test, y_pred_xgb)
        r2_xgb_test = r2_score(y_test, y_pred_xgb)
        print(f"MAE Test Set: {mae_xgb_test}")
        print(f"RMSE Test Set: {rmse_xgb_test}")
        print(f"R2 Score test Set: {r2_xgb_test}")

        # Gói model và preprocessor
        model_package = {
            "preprocessor": preprocessor,
            "xgb_model": xboost,
        }
        model_path = "/tmp/airbnb/xgb_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model_package, f)

        # Upload lên MinIO
        today = date.today().isoformat()
        client.fput_object(BUCKET_MODELS, f"{today}/xgb_model.pkl", model_path)
        print("Đã xong task.")

    init_db() >> crawl_data(fetch_info()) >> train_model()


etl_airbnb_ml = etl_airbnb_ml()
