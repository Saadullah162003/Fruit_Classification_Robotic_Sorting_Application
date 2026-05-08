"""
setup_dataset.py
----------------
Run this ONCE to create the required folder structure.
After running, place your fruit images inside the corresponding folders.
"""

import os

BASE   = os.path.dirname(os.path.abspath(__file__))
FRUITS = [
    "Apple", "Banana", "Orange", "Mango", "Strawberry",
    "Kiwi", "Pear", "Grape", "Pineapple", "Watermelon",
]

for split in ["train", "test"]:
    for fruit in FRUITS:
        path = os.path.join(BASE, "MY_data", split, fruit)
        os.makedirs(path, exist_ok=True)
        print(f"  ✅  {path}")

os.makedirs(os.path.join(BASE, "models"), exist_ok=True)

print("\n🎉  All directories created!")
print("\nNext steps:")
print("  1. Add fruit images into  MY_data/train/<FruitName>/  (at least 50 per class)")
print("  2. Add fruit images into  MY_data/test/<FruitName>/   (at least 10 per class)")
print("  3. Run:  python src/train.py")
print("  4. Run:  streamlit run app/app.py")
