import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

orders = pd.read_csv("order_clean_data.csv")
customers = pd.read_csv("customer_clean_data.csv")
products = pd.read_csv("product_clean_data.csv")

# missing values
orders["qty"] = orders["qty"].fillna(1)
orders["price"] = orders["price"].fillna(orders["price"].mean())

# duplicates
orders.drop_duplicates(inplace=True)
customers.drop_duplicates(inplace=True)
products.drop_duplicates(inplace=True)

# data types
orders["order_date"] = pd.to_datetime(orders["order_date"], dayfirst=True)
orders["price"] = orders["price"].astype(float)
orders["qty"] = orders["qty"].astype(int)

# outliers
Q1 = orders["price"].quantile(0.25)
Q3 = orders["price"].quantile(0.75)
IQR = Q3 - Q1

orders = orders[(orders["price"] >= Q1 - 1.5*IQR) & (orders["price"] <= Q3 + 1.5*IQR)]

# calculated column
orders["total_price"] = orders["qty"] * orders["price"]

# merge datasets
orders = orders.merge(customers, on="customer_id", how="left").merge(products, on="product_id", how="left")

# print(orders.head())

orders["month"] = orders["order_date"].dt.to_period("M")

monthly_sales = orders.groupby("month")["total_price"].sum()

monthly_sales.plot(kind="line")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.show()

category_sales = orders.groupby("category")["total_price"].sum()

category_sales.plot(kind="bar")
plt.title("Category-wise Revenue")
plt.xlabel("Category")
plt.ylabel("Revenue")
plt.show()

city_sales = orders.groupby("city")["total_price"].sum()

city_sales.plot(kind="bar")
plt.title("City-wise Revenue Distribution")
plt.xlabel("City")
plt.ylabel("Revenue")
plt.show()

plt.scatter(orders["age"], orders["total_price"])
plt.title("Age vs Revenue")
plt.xlabel("Age")
plt.ylabel("Revenue")
plt.show()

corr = orders[["qty", "price", "total_price", "age"]].corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

sns.histplot(orders["total_price"], bins=20, kde=True)
plt.title("Revenue Distribution")
plt.show()

top_customers = orders.groupby("customer_id")["total_price"].sum().sort_values(ascending=False).head(10)

print(top_customers)

category_perf = orders.groupby("category")["total_price"].sum().sort_values(ascending=False)

print("BEST CATEGORY:\n", category_perf.head(1))
print("WORST CATEGORY:\n", category_perf.tail(1))

orders["year"] = orders["order_date"].dt.year

yearly_sales = orders.groupby("year")["total_price"].sum()

growth = yearly_sales.pct_change() * 100

print(yearly_sales)
print(growth)

orders["profit"] = orders["price"] - orders["cost_price"]

city_profit = orders.groupby("city")[["total_price", "profit"]].sum()

print(city_profit)

clv = orders.groupby("customer_id")["total_price"].sum()

orders = orders.merge(clv.rename("CLV"), on="customer_id")
orders.to_csv("final_dataset.csv", index=False)

print(orders[["customer_id", "CLV"]].head())

