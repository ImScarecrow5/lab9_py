import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix

df = pd.read_csv("Rest_Data_processed.csv")
target = "Monthly_Revenue"
corr = df.corr(numeric_only=True)[target].drop(target)
corr = corr.sort_values(key=lambda x: abs(x), ascending=False)

one_feature = corr.index[0]
three_features = corr.index[:3].tolist()


X = df[[one_feature]]
y = df[target] / 100

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

variants = [
    ((16,), 500, 32, "adam", "relu"),
    ((32, 16), 700, 32, "adam", "relu"),
    ((32,), 500, 16, "sgd", "tanh")
]

pair_models = []
print("\nПарная регрессия")

for i, v in enumerate(variants, 1):
    model = MLPRegressor(
        hidden_layer_sizes=v[0],
        max_iter=v[1],
        batch_size=v[2],
        solver=v[3],
        activation=v[4],
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    rmse = mean_squared_error(y_test * 100, pred * 100) ** 0.5
    r2 = r2_score(y_test, pred)

    pair_models.append(model)

    print(i, "RMSE:", round(rmse, 2), "R2:", round(r2, 3))

best_pair = pair_models[0]
pair_pred = best_pair.predict(X_test) * 100

print("Прогноз при", one_feature, "= 60:",
      round(best_pair.predict(
          scaler.transform(pd.DataFrame({one_feature: [60]}))
      )[0] * 100, 2))

plt.figure()
plt.plot(best_pair.loss_curve_)
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.title("Ошибка обучения парной регрессии")
plt.grid()
plt.show()

order = X_test[:, 0].argsort()

plt.figure()
plt.scatter(X_test[:, 0], y_test * 100, label="Реальные данные")
plt.plot(X_test[order, 0], pair_pred[order], color="red", label="Прогноз")
plt.xlabel(one_feature + " (стандартизированный)")
plt.ylabel(target)
plt.legend()
plt.grid()
plt.show()


Xm = df[three_features]
ym = df[target] / 100

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    Xm, ym, test_size=0.2, random_state=42
)

scaler_m = StandardScaler()
X_train_m = scaler_m.fit_transform(X_train_m)
X_test_m = scaler_m.transform(X_test_m)

multi_models = []
print("\nМножественная регрессия")

for i, v in enumerate(variants, 1):
    model = MLPRegressor(
        hidden_layer_sizes=v[0],
        max_iter=v[1],
        batch_size=v[2],
        solver=v[3],
        activation=v[4],
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30
    )

    model.fit(X_train_m, y_train_m)
    pred = model.predict(X_test_m)

    rmse = mean_squared_error(y_test_m * 100, pred * 100) ** 0.5
    r2 = r2_score(y_test_m, pred)

    multi_models.append(model)

    print(i, "RMSE:", round(rmse, 2), "R2:", round(r2, 3))

best_multi = multi_models[0]
multi_pred = best_multi.predict(X_test_m) * 100

new_data = pd.DataFrame({
    "Number_of_Customers": [60],
    "Menu_Price": [30],
    "Marketing_Spend": [10]
})

print("Прогноз множественной регрессии:",
      round(best_multi.predict(
          scaler_m.transform(new_data[three_features])
      )[0] * 100, 2))

plt.figure()
plt.plot(best_multi.loss_curve_)
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.title("Ошибка обучения множественной регрессии")
plt.grid()
plt.show()

plt.figure()
plt.scatter(y_test_m * 100, multi_pred)
plt.xlabel("Реальные значения")
plt.ylabel("Предсказанные значения")
plt.title("Множественная регрессия")
plt.grid()
plt.show()


print("\nКлассификация диабета")

data = pd.read_csv("diabetes.csv")
features = ["Age", "Glucose", "BloodPressure", "Insulin"]

X = data[features]
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler_d = StandardScaler()
X_train = scaler_d.fit_transform(X_train)
X_test = scaler_d.transform(X_test)

class_variants = [
    ((16, 8), 300, 16, "adam", "relu"),
    ((32, 16), 400, 16, "adam", "relu"),
    ((16,), 300, 32, "sgd", "tanh")
]

class_models = []

for i, v in enumerate(class_variants, 1):
    model = MLPClassifier(
        hidden_layer_sizes=v[0],
        max_iter=v[1],
        batch_size=v[2],
        solver=v[3],
        activation=v[4],
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(i, "Точность:", round(accuracy_score(y_test, pred), 3))

    class_models.append(model)

best_class = class_models[0]

print("Матрица ошибок:")
print(confusion_matrix(y_test, best_class.predict(X_test)))

plt.figure()
plt.plot(best_class.loss_curve_)
plt.xlabel("Итерация")
plt.ylabel("Ошибка")
plt.title("Ошибка обучения классификатора")
plt.grid()
plt.show()

new_patient = pd.DataFrame(
    [[35, 120, 70, 80]],
    columns=features
)

new_patient = scaler_d.transform(new_patient)

result = best_class.predict(new_patient)[0]
probability = best_class.predict_proba(new_patient)[0]

print("Результат для нового набора данных:", result)
print("Вероятности классов:", probability)