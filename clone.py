# %%
import pandas as pd

df = pd.read_parquet("data/dados_clones.parquet")
df.head()
df.info()
df.shape
df.columns = df.columns.str.strip()

# %%
features = ['Massa(em kilos)','Estatura(cm)']
target = 'Status '

X = df[features]
y = df[target]


# %%
from sklearn import tree
model = tree.DecisionTreeClassifier()

model.fit(X=X, y=y)

# %%
import matplotlib.pyplot as plt
tree.plot_tree(model,
                max_depth=3,
               feature_names=features,
               class_names=model.classes_,
               filled=True)

# %%
