import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("world_population.csv")

# Select only needed columns
df_2020 = df[["Country/Territory", "2020 Population"]]

# Get top 10 countries by 2020 population
top10 = df_2020.sort_values(by="2020 Population", ascending=False).head(10)

# Plot bar graph
plt.figure(figsize=(12, 6))
plt.bar(top10["Country/Territory"], top10["2020 Population"], color="skyblue")
plt.title("Top 10 Countries by Population (2020)", fontsize=16)
plt.xlabel("Country", fontsize=12)
plt.ylabel("Population", fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()