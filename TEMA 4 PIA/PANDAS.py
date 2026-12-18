import pandas as pd
import numpy as np

# ============================================================
# PASO 2 - Generación de un Dataset
# ============================================================
myvector = np.array([1, 2, 3, 4, 5])
print("myvector:")
print(myvector)
print()

mydf1 = pd.DataFrame(myvector)
print("mydf1:")
print(mydf1)
print()

myarray = np.array([[10, 30, 20], [50, 40, 60], [1000, 2000, 3000]])
mydf2 = pd.DataFrame(myarray)
print("mydf2:")
print(mydf2)
print()

# ============================================================
# PASO 3 - Creación mediante diccionarios
# ============================================================
names = pd.Series(['SF', 'San Jose', 'Sacramento'])
sizes = pd.Series([852469, 1015785, 485199])
df = pd.DataFrame({'Cities': names, 'Size': sizes})
print(df)
print()

rownames = ['lentejas', 'espinacas', 'cerveza']
colnames = ['enero', 'febrero', 'marzo']
mydf = pd.DataFrame(np.array([[10, 30, 20], [50, 40, 60], [1000, 2000, 3000]]),
                    index=rownames, columns=colnames)
print("Compras:")
print(mydf)
print()

# ============================================================
# PASO 4 - Consulta de datos
# ============================================================
print("Compras de enero:")
print(mydf['enero'])
print()
print("Shape:", mydf.shape)
print("Columnas:", mydf.columns.tolist())
print("Tipos:\n", mydf.dtypes)
print()
print("Describe:")
print(mydf.describe())
print()

# ============================================================
# PASO 5 - Representación gráfica
# ============================================================
import matplotlib.pyplot as plt
mydf.plot()
plt.tight_layout()
plt.savefig("compras.png")
print("Gráfica guardada: compras.png")
plt.close()

# ============================================================
# PASO 6 - Trasposición
# ============================================================
df1 = pd.DataFrame({'a': [1, 0, 1], 'b': [0, 1, 1]}, dtype=int)
print("df1.T:")
print(df1.T)
mydf.T.plot()
plt.tight_layout()
plt.savefig("compras_T.png")
plt.close()

# ============================================================
# PASO 7 - Suma valor a valor
# ============================================================
df1 = pd.DataFrame({'a': [1, 0, 1], 'b': [0, 1, 1]}, dtype=int)
df2 = pd.DataFrame({'a': [3, 3, 3], 'b': [5, 5, 5]}, dtype=int)
print("df1 + df2:")
print(df1 + df2)
print()

# ============================================================
# PASO 8 - One-Hot Encoding
# ============================================================
# --- Spam (muestra inline) ---
df_spam = pd.DataFrame({
    'type': ['no_spam', 'no_spam', 'spam', 'no_spam', 'no_spam'],
    'text': ['Ya esta disponible su pedido', 'Revise sus mensajes',
             'Un iPhone gratis!!', 'Un 20% de descuento', 'Tienes un nuevo comentario']
})
print("Spam antes:")
print(df_spam.head())
df_spam['type'] = df_spam['type'].map({'no_spam': 0, 'spam': 1})
print("Spam después:")
print(df_spam.head())
print()

# --- Camisetas (muestra inline) ---
shirts = pd.DataFrame({
    'type': ['shirt'] * 11,
    'size': ['xxlarge','xxlarge','xlarge','xlarge','xlarge',
             'large','medium','small','small','xsmall','xsmall']
})
print("shirts before:")
print(shirts)
shirts['size'] = shirts['size'].replace(regex='xlarge', value=4)
shirts['size'] = shirts['size'].replace(regex='large',  value=3)
shirts['size'] = shirts['size'].replace(regex='medium', value=2)
shirts['size'] = shirts['size'].replace(regex='small',  value=1)
print("shirts after:")
print(shirts)
print()

# ============================================================
# PASO 9 - startswith, split, iloc
# ============================================================
df = pd.DataFrame({
    'Brand':    ['New Balance','New Balance','Under Armour','Nike','Adidas',
                 'Puma','Puma','Reebok','Under Armour','New Balance'],
    'Category': ['Dress','Jeans','Dress','Shoes','Sweater',
                 'Jeans','Jacket','Sweater','Sweater','Jacket'],
    'Color':    ['White','Black','Red','Green','White',
                 'Black','Red','Blue','Black','Yellow'],
    'Size':     ['xsmall','xsmall','medium','medium','medium',
                 'large','XXlarge','xsmall','XXlarge','xsmall'],
    'Material': ['Nylon','Silk','Wool','Cotton','Nylon',
                 'Polyester','Silk','Denim','Denim','Wool'],
    'Price':    [182, 57, 127, 77, 113, 176, 110, 127, 69, 174]
})
print("starting with xs:")
print(df[df['Size'].str.startswith('xs')])
print()
print("exclude xsmall:")
print(df[df['Size'] != 'xsmall'])
print()
df['sub1'] = df['Size'].str[:3]
df['sub2'] = df['Size'].str.split('a')
print(df)
print()
print("iloc[2:5, 2]:")
print(df.iloc[2:5, 2])
print()

# ============================================================
# PASO 10 - concat
# ============================================================
can_weather = pd.DataFrame({"city":["Vancouver","Toronto","Montreal"],
                            "temperature":[72,65,50],"humidity":[40,20,25]})
us_weather  = pd.DataFrame({"city":["SF","Chicago","LA"],
                            "temperature":[60,40,85],"humidity":[30,15,55]})
df = pd.concat([can_weather, us_weather], ignore_index=True)
print(df)
print()

summary = {'Quarter':['Q1','Q2','Q3','Q4'],
           'Cost':[-23500,-34000,-57000,-32000],
           'Revenue':[40000,40000,40000,40000]}
df = pd.DataFrame(summary)
df['Total'] = df[['Cost','Revenue']].sum(axis=1)
print(df)
print()

# ============================================================
# PASO 11 - Operar, añadir y borrar columnas
# ============================================================
df = pd.DataFrame.from_dict({'A':[1,2,3],'B':[4,5,6]},
                            orient='index', columns=['one','two','three'])
df['four']  = df['one'] * df['two']
df['three'] = df['two'] * df['two']
rand = np.random.randn(2)
df.insert(1, 'random', rand)
df['flag'] = df['one'] > 2
del df['two']
three = df.pop('three')
df['foo'] = 'bar'
print(df)