"""
Supermarket domain tools: menu search, cart, pricing, order placement.
These are plain Python functions wrapped as LangChain @tool functions so the
LLM can call them via function/tool calling (LangGraph react agent).
"""
import random
from langchain_core.tools import tool
from agents import memory

# ---------------------------------------------------------------------------
# 1) MENU DATA - 100 items across groceries / vegetables / fruits / dairy etc.
# ---------------------------------------------------------------------------

_ITEM_EMOJI = {
    "Tomato": "🍅", "Potato": "🥔", "Onion": "🧅", "Carrot": "🥕", "Cabbage": "🥬",
    "Cauliflower": "🥦", "Spinach": "🥬", "Broccoli": "🥦", "Cucumber": "🥒",
    "Capsicum": "🫑", "Green Chilli": "🌶️", "Garlic": "🧄", "Ginger": "🫚",
    "Beetroot": "🟣", "Pumpkin": "🎃", "Brinjal": "🍆", "Lady Finger": "🥒",
    "Peas": "🫛", "Sweet Corn": "🌽", "Sweet Potato": "🍠", "Radish": "🥕",
    "Lettuce": "🥬", "Mushroom": "🍄", "Zucchini": "🥒", "Beans": "🫘",
    "Apple": "🍎", "Banana": "🍌", "Orange": "🍊", "Mango": "🥭", "Grapes": "🍇",
    "Watermelon": "🍉", "Papaya": "🍈", "Pineapple": "🍍", "Strawberry": "🍓",
    "Pomegranate": "🔴", "Kiwi": "🥝", "Guava": "🍏", "Pear": "🍐", "Peach": "🍑",
    "Plum": "🟣", "Cherry": "🍒", "Blueberry": "🫐", "Lychee": "🍒", "Fig": "🟤",
    "Avocado": "🥑", "Lemon": "🍋", "Muskmelon": "🍈", "Custard Apple": "🍏",
    "Dragon Fruit": "🐉", "Coconut": "🥥",
    "Milk 1L": "🥛", "Curd 500g": "🥣", "Paneer 200g": "🧀", "Butter 100g": "🧈",
    "Cheese Slices": "🧀", "Cream 200ml": "🥛", "Ghee 500ml": "🧈",
    "Brown Bread": "🍞", "White Bread": "🍞", "Buns": "🥐",
    "Eggs (12 pack)": "🥚", "Yogurt Cup": "🥣", "Whipped Cream": "🍦",
    "Milk Powder": "🥛", "Tofu 200g": "🧊",
    "Basmati Rice 5kg": "🍚", "Wheat Flour 5kg": "🌾", "Sugar 1kg": "🍬",
    "Salt 1kg": "🧂", "Toor Dal 1kg": "🫘", "Moong Dal 1kg": "🫘",
    "Chana Dal 1kg": "🫘", "Cooking Oil 1L": "🛢️", "Olive Oil 500ml": "🫒",
    "Tea Powder 250g": "🍵", "Coffee Powder 200g": "☕", "Turmeric Powder 100g": "🟡",
    "Red Chilli Powder 100g": "🌶️", "Coriander Powder 100g": "🌿",
    "Garam Masala 100g": "🧂", "Pasta 500g": "🍝", "Noodles Pack": "🍜",
    "Breakfast Cereal": "🥣", "Oats 1kg": "🥣", "Honey 250g": "🍯",
    "Peanut Butter 340g": "🥜", "Jam 200g": "🍓", "Ketchup 500g": "🍅",
    "Soy Sauce 200ml": "🍶", "Vinegar 500ml": "🍶", "Biscuits Pack": "🍪",
    "Chocolate Bar": "🍫", "Potato Chips": "🍟", "Popcorn Pack": "🍿",
    "Namkeen Mixture 200g": "🥨", "Papad Pack": "🫓", "Pickle 200g": "🥒",
    "Bottled Water 1L": "💧", "Soft Drink 1.25L": "🥤", "Fruit Juice 1L": "🧃",
    "Ice Cream Tub": "🍨",
    "Dish Wash Liquid": "🧴", "Laundry Detergent 1kg": "🧺", "Toilet Cleaner": "🧴",
    "Floor Cleaner": "🧴", "Hand Wash 250ml": "🧴", "Shampoo 200ml": "🧴",
    "Soap Bar": "🧼", "Toothpaste": "🪥", "Tissue Box": "🧻",
    "Garbage Bags Pack": "🗑️", "Aluminium Foil": "🧻", "Cling Wrap": "🧻",
    "Chicken Breast 500g": "🍗", "Chicken Curry Cut 1kg": "🍗", "Mutton 500g": "🥩",
    "Fish Fillet 500g": "🐟", "Prawns 250g": "🦐", "Frozen Peas 500g": "🫛",
    "Frozen Corn 500g": "🌽", "Frozen French Fries": "🍟",
    "Frozen Paratha Pack": "🫓", "Veg Nuggets Pack": "🍗",
}

_CATEGORY_EMOJI = {
    "Vegetables": "🥕",
    "Fruits": "🍎",
    "Dairy & Bakery": "🥛",
    "Groceries & Pantry": "🛒",
    "Household": "🧽",
    "Frozen & Meat": "🍗",
}


def _emoji_for(name: str, category: str) -> str:
    return _ITEM_EMOJI.get(name, _CATEGORY_EMOJI.get(category, "🛒"))


def _build_menu():
    items = []

    vegetables = [
        "Tomato", "Potato", "Onion", "Carrot", "Cabbage", "Cauliflower", "Spinach",
        "Broccoli", "Cucumber", "Capsicum", "Green Chilli", "Garlic", "Ginger",
        "Beetroot", "Pumpkin", "Brinjal", "Lady Finger", "Peas", "Sweet Corn",
        "Sweet Potato", "Radish", "Lettuce", "Mushroom", "Zucchini", "Beans",
    ]
    fruits = [
        "Apple", "Banana", "Orange", "Mango", "Grapes", "Watermelon", "Papaya",
        "Pineapple", "Strawberry", "Pomegranate", "Kiwi", "Guava", "Pear",
        "Peach", "Plum", "Cherry", "Blueberry", "Lychee", "Fig", "Avocado",
        "Lemon", "Muskmelon", "Custard Apple", "Dragon Fruit", "Coconut",
    ]
    dairy_and_bakery = [
        "Milk 1L", "Curd 500g", "Paneer 200g", "Butter 100g", "Cheese Slices",
        "Cream 200ml", "Ghee 500ml", "Brown Bread", "White Bread", "Buns",
        "Eggs (12 pack)", "Yogurt Cup", "Whipped Cream", "Milk Powder", "Tofu 200g",
    ]
    groceries_and_pantry = [
        "Basmati Rice 5kg", "Wheat Flour 5kg", "Sugar 1kg", "Salt 1kg", "Toor Dal 1kg",
        "Moong Dal 1kg", "Chana Dal 1kg", "Cooking Oil 1L", "Olive Oil 500ml",
        "Tea Powder 250g", "Coffee Powder 200g", "Turmeric Powder 100g",
        "Red Chilli Powder 100g", "Coriander Powder 100g", "Garam Masala 100g",
        "Pasta 500g", "Noodles Pack", "Breakfast Cereal", "Oats 1kg", "Honey 250g",
        "Peanut Butter 340g", "Jam 200g", "Ketchup 500g", "Soy Sauce 200ml",
        "Vinegar 500ml", "Biscuits Pack", "Chocolate Bar", "Potato Chips",
        "Popcorn Pack", "Namkeen Mixture 200g", "Papad Pack", "Pickle 200g",
        "Bottled Water 1L", "Soft Drink 1.25L", "Fruit Juice 1L", "Ice Cream Tub",
    ]
    household = [
        "Dish Wash Liquid", "Laundry Detergent 1kg", "Toilet Cleaner", "Floor Cleaner",
        "Hand Wash 250ml", "Shampoo 200ml", "Soap Bar", "Toothpaste", "Tissue Box",
        "Garbage Bags Pack", "Aluminium Foil", "Cling Wrap",
    ]
    frozen_and_meat = [
        "Chicken Breast 500g", "Chicken Curry Cut 1kg", "Mutton 500g", "Fish Fillet 500g",
        "Prawns 250g", "Frozen Peas 500g", "Frozen Corn 500g", "Frozen French Fries",
        "Frozen Paratha Pack", "Veg Nuggets Pack",
    ]

    def add_all(names, category, base_low, base_high):
        for n in names:
            items.append({
                "name": n,
                "category": category,
                "price": round(random.uniform(base_low, base_high), 2),
                "unit": "each" if category in ("Fruits", "Vegetables") else "pack",
                "emoji": _emoji_for(n, category),
            })

    add_all(vegetables, "Vegetables", 0.8, 3.5)
    add_all(fruits, "Fruits", 1.0, 6.0)
    add_all(dairy_and_bakery, "Dairy & Bakery", 1.5, 6.5)
    add_all(groceries_and_pantry, "Groceries & Pantry", 1.5, 12.0)
    add_all(household, "Household", 2.0, 9.0)
    add_all(frozen_and_meat, "Frozen & Meat", 3.5, 15.0)

    for idx, item in enumerate(items, start=1):
        item["id"] = idx

    return items


MENU = _build_menu()  # ~100+ items


# ---------------------------------------------------------------------------
# 2) TOOLS the LLM can call
# ---------------------------------------------------------------------------

def _find_item(name: str):
    name_l = name.lower().strip()
    exact = [m for m in MENU if m["name"].lower() == name_l]
    if exact:
        return exact[0]
    partial = [m for m in MENU if name_l in m["name"].lower()]
    return partial[0] if partial else None


def make_supermarket_tools(session_id: str):
    """Builds tool functions bound to a specific user session's cart."""

    @tool
    def search_menu(query: str) -> str:
        """Search the supermarket menu for items matching a name or category
        (e.g. 'apple', 'vegetables', 'milk'). Returns matching items with price."""
        query_l = query.lower().strip()
        matches = [
            m for m in MENU
            if query_l in m["name"].lower() or query_l in m["category"].lower()
        ]
        if not matches:
            return f"No items found matching '{query}'. Try a different word."
        matches = matches[:20]
        lines = [f"- {m['name']} ({m['category']}): ${m['price']} / {m['unit']}" for m in matches]
        return "Found items:\n" + "\n".join(lines)

    @tool
    def list_categories() -> str:
        """List all available product categories in the supermarket."""
        cats = sorted(set(m["category"] for m in MENU))
        return "Categories: " + ", ".join(cats)

    @tool
    def add_to_cart(item_name: str, quantity: int = 1) -> str:
        """Add an item to the user's shopping cart by name, with an optional quantity."""
        item = _find_item(item_name)
        if not item:
            return f"Could not find '{item_name}' in the menu. Try search_menu first."
        cart = memory.get_cart(session_id)
        for c in cart:
            if c["id"] == item["id"]:
                c["quantity"] += quantity
                return f"Updated {item['name']} quantity to {c['quantity']} in your cart."
        cart.append({**item, "quantity": quantity})
        return f"Added {quantity} x {item['name']} (${item['price']} each) to your cart."

    @tool
    def view_cart() -> str:
        """Show all items currently in the user's shopping cart."""
        cart = memory.get_cart(session_id)
        if not cart:
            return "Your cart is empty."
        lines = [f"- {c['quantity']} x {c['name']} (${c['price']} each)" for c in cart]
        return "Your cart:\n" + "\n".join(lines)

    @tool
    def calculate_price() -> str:
        """Calculate the total price of all items currently in the user's cart."""
        cart = memory.get_cart(session_id)
        if not cart:
            return "Your cart is empty, total is $0.00."
        total = sum(c["price"] * c["quantity"] for c in cart)
        return f"Total price for {len(cart)} item type(s): ${total:.2f}"

    @tool
    def place_order(delivery_address: str) -> str:
        """Place the order for everything in the cart, delivering to the given address.
        Only call this once the user has given a delivery address."""
        cart = memory.get_cart(session_id)
        if not cart:
            return "Your cart is empty, add some items before placing an order."
        total = sum(c["price"] * c["quantity"] for c in cart)
        item_summary = ", ".join(f"{c['quantity']}x {c['name']}" for c in cart)
        memory.clear_cart(session_id)
        return (
            f"ORDER_PLACED | address={delivery_address} | total=${total:.2f} | "
            f"items={item_summary}"
        )

    return [search_menu, list_categories, add_to_cart, view_cart, calculate_price, place_order]
