# %%
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df.head()
# %%

df['aprovado'] = (df['nota'] > 5).astype(int)

# %%
plt.plot(df['cerveja'], df['aprovado'], 'o', color='royalblue')
plt.grid(True)
plt.title("Cerveja x Aprovado")
plt.xlabel("Cerveja")
plt.ylabel("Aprovado")
# %%

from sklearn import linear_model
from sklearn import tree
from sklearn import naive_bayes

reg = linear_model.LogisticRegression(penalty=None,
                                      fit_intercept=True)

reg.fit(df[['cerveja']], df['aprovado'])

reg_predict = reg.predict(df[['cerveja']].drop_duplicates())
reg_prob = reg.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

arvore_full = tree.DecisionTreeClassifier(random_state=42)
# Fixed: passed df[['cerveja']] as a DataFrame instead of a Series
arvore_full.fit(df[['cerveja']], df['aprovado'])

arvore_full_predict = arvore_full.predict(df[['cerveja']].drop_duplicates())
arvore_full_prob = arvore_full.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

arvore_d2 = tree.DecisionTreeClassifier(random_state=42, max_depth=2)
# Fixed: passed df[['cerveja']] as a DataFrame instead of a Series
arvore_d2.fit(df[['cerveja']], df['aprovado'])

arvore_d2_predict = arvore_d2.predict(df[['cerveja']].drop_duplicates())
arvore_d2_prob = arvore_d2.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

nb = naive_bayes.GaussianNB()

nb.fit(df[['cerveja']], df['aprovado'])

nb_predict = nb.predict(df[['cerveja']].drop_duplicates())
nb_prob = nb.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

plt.plot(df['cerveja'], df['aprovado'], 'o', color='royalblue')
plt.grid(True)
plt.title("Cerveja x Aprovado")
plt.xlabel("Cerveja")
plt.ylabel("Aprovado")
plt.plot(df['cerveja'].drop_duplicates(), reg_predict, color='tomato')
plt.plot(df['cerveja'].drop_duplicates(), reg_prob, color='red')
#plt.plot(df['cerveja'].drop_duplicates(), arvore_full_predict, color='green')
#plt.plot(df['cerveja'].drop_duplicates(), arvore_full_prob, color='magenta')
plt.plot(df['cerveja'].drop_duplicates(), arvore_d2_predict, color='blue')
plt.plot(df['cerveja'].drop_duplicates(), arvore_d2_prob, color='black')
plt.plot(df['cerveja'].drop_duplicates(), nb_predict, color='orange')
plt.plot(df['cerveja'].drop_duplicates(), nb_prob, color='purple')


plt.hlines(0.5, xmin=1, xmax=9, linestyle='--', color='black')

plt.legend(['Observação',
            "reg_predict", 
            "reg_prob", 
            #"arvore_full_predict", 
            #"arvore_full_prob", 
            "arvore_d2_predict", 
            "arvore_d2_prob", 
            "nb_predict", 
            "nb_prob" ])
# %%