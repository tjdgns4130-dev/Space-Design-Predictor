
import pandas as pd
import joblib

# 저장된 모델 불러오기
model = joblib.load("house_price_model.pkl")

def predict_price():
    print("\n[주택 가격 예측]")

    house = {
        "OverallQual": int(input("주택 전반 품질 (1~10): ")),
        "GrLivArea": float(input("지상층 면적 (제곱피트): ")),
        "YearBuilt": int(input("건축 연도: ")),
        "GarageCars": int(input("차고 수용 차량 수: ")),
        "TotalBsmtSF": float(input("지하실 면적 (제곱피트): ")),
        "FullBath": int(input("욕실 수: ")),
        "LotArea": float(input("대지 면적 (제곱피트): ")),
        "KitchenQual": input("주방 품질 (Ex/Gd/TA/Fa/Po): "),
        "ExterQual": input("외장 품질 (Ex/Gd/TA/Fa/Po): ")
    }

    return model.predict(pd.DataFrame([house]))[0]


while True:
    print("\n===== 주택 가격 예측 프로그램 =====")
    print("1. 주택 가격 예측")
    print("2. 두 주택 가격 비교")
    print("3. 주택 조건 변화 비교")
    print("4. 종료")

    choice = input("메뉴 선택: ")

    if choice == "1":
        price = predict_price()
        print(f"예상 주택 가격: ${price:,.0f}")

    elif choice == "2":
        print("\n첫 번째 주택 정보를 입력하세요.")
        price1 = predict_price()

        print("\n두 번째 주택 정보를 입력하세요.")
        price2 = predict_price()

        print(f"\n첫 번째 주택: ${price1:,.0f}")
        print(f"두 번째 주택: ${price2:,.0f}")
        print(f"가격 차이: ${abs(price1-price2):,.0f}")

    elif choice == "3":
        print("\n기존 주택 정보를 입력하세요.")
        original = predict_price()

        print("\n변경된 주택 정보를 입력하세요.")
        changed = predict_price()

        difference = changed - original

        print(f"\n기존 예상 가격: ${original:,.0f}")
        print(f"변경 후 예상 가격: ${changed:,.0f}")
        print(f"가격 변화: ${difference:,.0f}")

    elif choice == "4":
        print("프로그램을 종료합니다.")
        break

    else:
        print("잘못된 메뉴입니다. 다시 선택하세요.")
