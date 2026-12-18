import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Rest_Data.csv")

print("1) Очистка данных")

numeric_cols = df.select_dtypes(include="number").columns

negative_mask = (df[numeric_cols] < 0).any(axis=1)
df = df.loc[~negative_mask].copy()

outlier_mask = pd.Series(False, index=df.index)

for col in numeric_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_mask |= (df[col] < lower) | (df[col] > upper)

df = df.loc[~outlier_mask].copy()
df = df.fillna(df.mean(numeric_only=True))
df["Number_of_Customers"] = df["Number_of_Customers"].round().astype(int)

print("Размер таблицы:", df.shape)
print("Количество пропусков:", df.isnull().sum().sum())

target = "Monthly_Revenue"

correlations = df.corr(numeric_only=True)[target].drop(target)
correlations = correlations.sort_values(
    key=lambda x: x.abs(), ascending=False
)

print("\nКорреляция с доходом:")
print(correlations)

# 2) Парная линейная регрессия

print("\n2) Парная линейная регрессия")

X = df[["Number_of_Customers"]]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("Свободный член:", model.intercept_)
print("Коэффициент:", model.coef_[0])
print("RMSE:", rmse)
print("R2:", r2)

print("Прогноз при 60 клиентах:",
      model.predict(pd.DataFrame({"Number_of_Customers": [60]}))[0])

plt.scatter(X_test, y_test)
plt.plot(X_test, y_pred, color="red")
plt.xlabel("Количество клиентов")
plt.ylabel("Месячный доход")
plt.title("Парная линейная регрессия")
plt.show()

# 3) Полиномиальная регрессия

print("\n3) Полиномиальная регрессия")

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_poly_pred = poly_model.predict(X_test_poly)

rmse_poly = mean_squared_error(y_test, y_poly_pred) ** 0.5
r2_poly = r2_score(y_test, y_poly_pred)

print("RMSE:", rmse_poly)
print("R2:", r2_poly)

print("\nСравнение моделей:")
print("Линейная RMSE:", rmse)
print("Полиномиальная RMSE:", rmse_poly)
print("Линейная R2:", r2)
print("Полиномиальная R2:", r2_poly)

plt.scatter(X_test, y_test)

x_line = pd.DataFrame({
    "Number_of_Customers":
    range(int(X_test.min().iloc[0]), int(X_test.max().iloc[0]) + 1)
})

y_line = poly_model.predict(poly.transform(x_line))

plt.plot(x_line, y_line, color="red")
plt.xlabel("Количество клиентов")
plt.ylabel("Месячный доход")
plt.title("Полиномиальная регрессия")
plt.show()

# 4) Множественная линейная регрессия

print("\n4) Множественная линейная регрессия")

features = correlations.abs().nlargest(3).index.tolist()

print("Используемые признаки:", features)

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

multi_model = LinearRegression()
multi_model.fit(X_train, y_train)

y_multi_pred = multi_model.predict(X_test)

rmse_multi = mean_squared_error(y_test, y_multi_pred) ** 0.5
r2_multi = r2_score(y_test, y_multi_pred)

print("Свободный член:", multi_model.intercept_)
print("Коэффициенты:", multi_model.coef_)
print("RMSE:", rmse_multi)
print("R2:", r2_multi)

new_data = pd.DataFrame({
    "Number_of_Customers": [60],
    "Menu_Price": [30],
    "Marketing_Spend": [50]
})

print("Прогноз месячного дохода:",
      multi_model.predict(new_data)[0])

plt.scatter(y_test, y_multi_pred)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)
plt.xlabel("Реальные значения")
plt.ylabel("Предсказанные значения")
plt.title("Множественная линейная регрессия")
plt.show()
