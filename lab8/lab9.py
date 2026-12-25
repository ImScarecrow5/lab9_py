import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("Rest_Data.csv")

numeric_cols = df.select_dtypes(include="number").columns

negative_mask = (df[numeric_cols] < 0).any(axis=1)
df = df.loc[~negative_mask].copy()

outlier_mask = pd.Series(False, index=df.index)

for col in numeric_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
    outlier_mask = outlier_mask | outliers

df = df.loc[~outlier_mask].copy()
df = df.fillna(df.mean(numeric_only=True))
df["Number_of_Customers"] = df["Number_of_Customers"].round().astype(int)


target = "Monthly_Revenue"
correlation = df.corr(numeric_only=True)[target].drop(target)
correlation = correlation.sort_values(key=lambda values: values.abs(), ascending=False)

print("\nКорреляция с Monthly_Revenue:")
print(correlation.to_string())

one_feature = correlation.index[0]
three_features = correlation.index[:3].tolist()

print("\nПризнак для парной регрессии:", one_feature)
print("Признаки для множественной регрессии:", three_features)


def show_metrics(name, y_test, y_pred):
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.3f}")

    return rmse, r2


# 1. Парная линейная регрессия

X = df[[one_feature]]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

linear_metrics = show_metrics(
    "Парная линейная регрессия", y_test, y_pred_linear
)

print("Прогноз при Number_of_Customers = 60:",
      round(linear_model.predict(pd.DataFrame({one_feature: [60]}))[0], 2))

x_line = pd.DataFrame({one_feature: sorted(df[one_feature])})
y_line = linear_model.predict(x_line)

plt.figure(figsize=(8, 5))
plt.scatter(df[one_feature], df[target], alpha=0.45, label="Исходные данные")
plt.plot(x_line[one_feature], y_line, color="red", label="Линейная регрессия")
plt.xlabel(one_feature)
plt.ylabel(target)
plt.title("Парная линейная регрессия")
plt.legend()
plt.tight_layout()
plt.show()


# 2. Полиномиальная регрессия

poly_model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

poly_model.fit(X_train, y_train)

y_pred_poly = poly_model.predict(X_test)

poly_metrics = show_metrics(
    "Полиномиальная регрессия", y_test, y_pred_poly
)

print("Прогноз полиномиальной модели при Number_of_Customers = 60:",
      round(poly_model.predict(pd.DataFrame({one_feature: [60]}))[0], 2))

x_curve = pd.DataFrame({one_feature: sorted(df[one_feature])})
y_curve = poly_model.predict(x_curve)

plt.figure(figsize=(8, 5))
plt.scatter(df[one_feature], df[target], alpha=0.4, label="Исходные данные")
plt.plot(x_curve[one_feature], y_curve, color="red",
         label="Полиномиальная модель, степень 2")
plt.xlabel(one_feature)
plt.ylabel(target)
plt.title("Полиномиальная регрессия")
plt.legend()
plt.tight_layout()
plt.show()


# 3. Множественная линейная регрессия

X_multi = df[three_features]

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multi, y, test_size=0.2, random_state=42
)

multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)

y_pred_multi = multi_model.predict(X_test_m)

multi_metrics = show_metrics(
    "Множественная линейная регрессия", y_test_m, y_pred_multi
)

example = pd.DataFrame({
    "Number_of_Customers": [60],
    "Menu_Price": [30],
    "Marketing_Spend": [10]
})

print("Прогноз множественной модели:",
      round(multi_model.predict(example[three_features])[0], 2))


plt.figure(figsize=(7, 5))
plt.scatter(y_test_m, y_pred_multi, alpha=0.6)

low = min(y_test_m.min(), y_pred_multi.min())
high = max(y_test_m.max(), y_pred_multi.max())

plt.plot([low, high], [low, high], color="red",
         label="Идеальное совпадение")

plt.xlabel("Фактические значения")
plt.ylabel("Предсказанные значения")
plt.title("Множественная линейная регрессия")
plt.legend()
plt.tight_layout()
plt.show()


df.to_csv("Rest_Data_processed.csv", index=False, encoding="utf-8-sig")

print("\nСравнение моделей:")
print(f"Парная линейная: RMSE={linear_metrics[0]:.2f}, R2={linear_metrics[1]:.3f}")
print(f"Полиномиальная: RMSE={poly_metrics[0]:.2f}, R2={poly_metrics[1]:.3f}")
print(f"Множественная: RMSE={multi_metrics[0]:.2f}, R2={multi_metrics[1]:.3f}")

print("\nОчищенный датасет сохранён.")