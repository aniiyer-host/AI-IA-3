# py -m pip install [package_name]

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules
import matplotlib.pyplot as plt

df = pd.read_csv("data/dataset.csv")

df = df[['danceability', 'energy', 'tempo', 'popularity']]

# print(df.head())
# print(df.info())
# print(df.describe())


#divide on basis of public reception
def categorize(val, low, high):
    if val < low:
        return "Low"
    elif val < high:
        return "Medium"
    else:
        return "High"

# Categorize data
df['danceability'] = df['danceability'].apply(lambda x: "Danceability_" + categorize(x, 0.4, 0.7))
df['energy'] = df['energy'].apply(lambda x: "Energy_" + categorize(x, 0.4, 0.7))
df['tempo'] = df['tempo'].apply(lambda x: "Tempo_" + categorize(x, 90, 120))
df['popularity'] = df['popularity'].apply(lambda x: "Popularity_" + categorize(x, 40, 70))
#print(df.head())



#convert to transactions
transactions = df.values.tolist()

te = TransactionEncoder()
te_data = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_data, columns=te.columns_)
#print(df_encoded.head())

#understand how many songs are categorized how
frequent_itemsets = apriori(df_encoded, min_support=0.1, use_colnames=True, max_len=3)
# print(frequent_itemsets.sort_values(by="support", ascending=False).head())  for all categories
# print(frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) > 1)].head())  to combine categories eg:  energy and dancability 


#add rules and association
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)
# print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]) all atributtes

# final filtering for correlation between categories
rules = rules[(rules['lift'] > 1) & (rules['confidence'] > 0.6)]
# print(rules.sort_values(by="confidence", ascending=False).head())


# cleaning the output
def clean_rules(rules):
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    return rules

rules = clean_rules(rules)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())


#Graphs
# Sort rules by confidence
top_rules = rules.sort_values(by="confidence", ascending=False).head(5)

plt.figure()
plt.barh(top_rules['antecedents'] + " → " + top_rules['consequents'],top_rules['confidence'])

plt.xlabel("Confidence")
plt.ylabel("Rules")
plt.title("Top 5 Association Rules by Confidence")

plt.tight_layout()
plt.show()