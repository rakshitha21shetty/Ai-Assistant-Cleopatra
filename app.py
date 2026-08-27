import os
import uuid
import datetime as dt
from flask import Flask, request, jsonify, render_template, session, Response
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from agents.orchestrator import route_message
from agents import memory
from tools.supermarket_tools import MENU
from tools.calendar_tools import add_calendar_event
from tools.invoice_pdf import build_invoice_pdf

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")
CORS(app)

MAIN_MENU_OPTIONS = [
    {"key": "supermarket", "label": "a. Place an order in the supermarket"},
    {"key": "reminder", "label": "b. Add a reminder to your calendar"},
    {"key": "weather", "label": "c. Check the weather in a place"},
    {"key": "qa", "label": "d. Ask a question"},
]


def _get_session_id():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/menu", methods=["GET"])
def get_menu():
    """Returns the main menu options + ensures a session id exists."""
    _get_session_id()
    return jsonify({"options": MAIN_MENU_OPTIONS})


@app.route("/api/chat", methods=["POST"])
def chat():
    """Main entry point: {agent: 'supermarket'|'reminder'|'weather'|'qa', message: str}"""
    data = request.get_json(force=True)
    agent = data.get("agent")
    message = (data.get("message") or "").strip()

    if agent not in {"supermarket", "reminder", "weather", "qa"}:
        return jsonify({"error": "invalid agent"}), 400
    if not message:
        return jsonify({"error": "empty message"}), 400

    session_id = _get_session_id()
    result = route_message(session_id, agent, message)
    return jsonify(result)


@app.route("/api/supermarket/menu", methods=["GET"])
def supermarket_menu():
    """Full product grid for the storefront UI (~100 items with emoji icons)."""
    _get_session_id()
    return jsonify({"items": MENU})


@app.route("/api/supermarket/cart", methods=["GET"])
def supermarket_get_cart():
    session_id = _get_session_id()
    cart = memory.get_cart(session_id)
    total = sum(c["price"] * c["quantity"] for c in cart)
    return jsonify({"cart": cart, "total": round(total, 2)})


@app.route("/api/supermarket/cart/add", methods=["POST"])
def supermarket_add_to_cart():
    session_id = _get_session_id()
    data = request.get_json(force=True)
    item_id = data.get("item_id")
    quantity = max(1, int(data.get("quantity", 1)))

    item = next((m for m in MENU if m["id"] == item_id), None)
    if not item:
        return jsonify({"error": "item not found"}), 404

    cart = memory.get_cart(session_id)
    for c in cart:
        if c["id"] == item["id"]:
            c["quantity"] += quantity
            break
    else:
        cart.append({**item, "quantity": quantity})

    total = sum(c["price"] * c["quantity"] for c in cart)
    return jsonify({"cart": cart, "total": round(total, 2)})


@app.route("/api/supermarket/cart/remove", methods=["POST"])
def supermarket_remove_from_cart():
    session_id = _get_session_id()
    data = request.get_json(force=True)
    item_id = data.get("item_id")

    cart = memory.get_cart(session_id)
    cart[:] = [c for c in cart if c["id"] != item_id]

    total = sum(c["price"] * c["quantity"] for c in cart)
    return jsonify({"cart": cart, "total": round(total, 2)})


@app.route("/api/supermarket/order", methods=["POST"])
def supermarket_place_order():
    """Places the order: clears the cart, adds a Google Calendar delivery
    reminder, and returns an itemized invoice for the app to display."""
    session_id = _get_session_id()
    data = request.get_json(force=True)
    address = (data.get("address") or "").strip()

    if not address:
        return jsonify({"error": "A delivery address is required."}), 400

    cart = memory.get_cart(session_id)
    if not cart:
        return jsonify({"error": "Your cart is empty."}), 400

    total = sum(c["price"] * c["quantity"] for c in cart)
    items_summary = [
        {"name": c["name"], "quantity": c["quantity"], "price": c["price"]}
        for c in cart
    ]
    memory.clear_cart(session_id)

    delivery_time = dt.datetime.now() + dt.timedelta(minutes=30)
    calendar_result = add_calendar_event(
        summary="Supermarket delivery arriving",
        start_dt=delivery_time,
        duration_minutes=15,
        description=f"Order total: ${total:.2f} | Deliver to: {address}",
    )

    return jsonify({
        "status": "ok",
        "order_id": uuid.uuid4().hex[:8].upper(),
        "placed_at": dt.datetime.now().isoformat(),
        "total": round(total, 2),
        "items": items_summary,
        "address": address,
        "calendar_result": calendar_result,
    })


@app.route("/api/supermarket/invoice/pdf", methods=["POST"])
def supermarket_invoice_pdf():
    """Generates a downloadable PDF for an already-placed order. The client
    sends back the invoice data it received from /api/supermarket/order,
    since the cart itself is cleared once the order is placed."""
    data = request.get_json(force=True)
    order_id = data.get("order_id", "UNKNOWN")
    placed_at = data.get("placed_at", "")
    address = data.get("address", "")
    items = data.get("items", [])
    total = data.get("total", 0)

    if not items:
        return jsonify({"error": "No invoice items provided."}), 400

    pdf_bytes = build_invoice_pdf(order_id, placed_at, address, items, total)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="invoice_{order_id}.pdf"'},
    )


@app.route("/api/reset", methods=["POST"])
def reset():
    """Clears conversation memory + cart for this session (used by 'Main Menu' button)."""
    session_id = _get_session_id()
    memory.clear_history(session_id)
    memory.clear_cart(session_id)
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
