# %%

import pandas as pd

df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df.head()
# %%
from sklearn import linear_model
from sklearn import tree

X= df[['cerveja']] # matriz
y = df['nota'] #vetor

reg = linear_model.LinearRegression()

reg.fit(X,y)

a,b = reg.intercept_, reg.coef_[0]

predict_reg = reg.predict(X.drop_duplicates())
arvore_full = tree.DecisionTreeRegressor(random_state=42)

arvore_full.fit(X,y)

predict_tree = arvore_full.predict(X.drop_duplicates())
# %%
import matplotlib.pyplot as plt 

plt.plot(X['cerveja'], y, 'o')
plt.grid(True)
plt.title("Relação cerveja x nota")
plt.ylabel("nota")
plt.xlabel("cerveja")

plt.plot(X.drop_duplicates()['cerveja'],predict_reg)
plt.plot(X.drop_duplicates()['cerveja'],predict_tree)
plt.legend(['Observado', f'y = {a:.3f} + {b:.3f}x', 'Árvore de Decisão'])
# %%
