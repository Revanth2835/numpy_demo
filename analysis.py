import numpy as np

# Load CSV with headers (names=True) and auto-detect dtypes
data = np.genfromtxt('sales.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')

print("Column names:", data.dtype.names)
print("First 3 rows:\n", data[:3])

dates = data['Date']        # array of strings
products = data['Product']  # array of strings
prices = data['Price'].astype(float)      # convert to numeric
quantities = data['Quantity'].astype(int)
regions = data['Region']

''' 
Creating a environment in python 
1. python -m venv .venv 
2. .\.venv\Scripts\activate 

'''


n = len(data)
print("rows:", n)
print("columns:", data.dtype.names)
total_sales = prices * quantities        # vectorized, fast
# view first 6
for i in range(min(6, n)):
    print(dates[i], products[i], total_sales[i])
unique_products, inv = np.unique(products, return_inverse=True)
sales_per_product = np.bincount(inv, weights=total_sales)   # sum of sales per product
count_per_product = np.bincount(inv)
mean_price_per_product = np.bincount(inv, weights=prices) / count_per_product

for p, s, c, mp in zip(unique_products, sales_per_product, count_per_product, mean_price_per_product):
    print(p, "total sales =", s, "count =", int(c), "mean price =", round(mp,2))


mask = total_sales > 50     # boolean array
big_sales_rows = data[mask] # structured array filtered
print("rows with sales > 50:", big_sales_rows)

discounted_prices = prices * 0.9   # broadcasting scalar across array

# new totals after discount
discounted_totals = discounted_prices * quantities
print(discounted_prices)
print(discounted_totals)

unique_dates, inv_dates = np.unique(dates, return_inverse=True)
daily_totals = np.bincount(inv_dates, weights=total_sales)

# 3-day centered moving average (same-length)
window = 3
ma = np.convolve(daily_totals, np.ones(window)/window, mode='same')

for d, tot, m in zip(unique_dates, daily_totals, ma):
    print(d, "total:", tot, "3-day MA:", round(m,2))