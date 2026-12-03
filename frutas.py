# %%
import pandas as pd
df = pd.read_excel("data/dados_frutas.xlsx")
df.head()
# %%
from sklearn import tree

arvore = tree.DecisionTreeClassifier()
# %%
y = df['Fruta']
caracteristicas = ['Arredondada','Suculenta','Vermelha','Doce']
X = df[caracteristicas]

# %%
arvore.fit(X,y)
# %%
arvore.predict([[0,0,1,0]])
# %%
import matplotlib.pyplot as plt
tree.plot_tree(arvore, feature_names=caracteristicas, 
               class_names=arvore.classes_, 
               filled=True)    
# %%
