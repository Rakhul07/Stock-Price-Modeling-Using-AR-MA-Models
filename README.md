# Stock-Price-Modeling-Using-AR-MA-Models




# 1) Install deps
!pip -q install pandas numpy matplotlib statsmodels

# 2) Upload the script (and optionally your CSV)
from google.colab import files
files.upload()  # upload: stock_price_ar_ma_arma_pipeline.py (+ optional: your_data.csv)

# 3) Run
!python stock_price_ar_ma_arma_pipeline.py              # built-in sample data

# OR: upload a CSV interactively from inside the script
!python stock_price_ar_ma_arma_pipeline.py --use-colab-upload

# OR: run with an uploaded CSV by name
# !python stock_price_ar_ma_arma_pipeline.py --csv your_data.csv --date-col Date --price-col Close
