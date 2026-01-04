import pandas as pd

# Load Data
search = pd.read_csv("Data/category_demand.csv")
city = pd.read_csv("Data/city_demand.csv")
gap = pd.read_csv("Data/demand_vs_business_gap.csv")

print("Data Loaded Successfully")
print(search.head())
print(city.head())
print(gap.head())
print("\nTop Most Demanded Services")
print(search.sort_values(by="total_searches", ascending=False))
print("\nTop Demand Cities")
print(city.sort_values(by="total_searches", ascending=False))

gap["Demand_Gap"] = gap["total_searches"] - gap["total_businesses"]

critical = gap.sort_values(by="Demand_Gap", ascending=False)

print("\n🔥 HIGH DEMAND BUT LOW BUSINESS AREAS 🔥")
print(critical.head(10))

import matplotlib.pyplot as plt
import seaborn as sns

# Service Demand Graph
plt.figure(figsize=(8,5))
sns.barplot(x="total_searches", y="category", data=search)
plt.title("Top Service Demand")
plt.show()

# City Demand Graph
plt.figure(figsize=(8,5))
sns.barplot(x="total_searches", y="city", data=city)
plt.title("Top City Demand")
plt.show()


from sklearn.linear_model import LinearRegression
import numpy as np

data = search["total_searches"]

X = np.arange(len(data)).reshape(-1,1)
y = data.values

model = LinearRegression()
model.fit(X,y)

future = model.predict([[len(data)+1]])

print("\n📈 Predicted Next Demand Growth:", int(future))
