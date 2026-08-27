const AGENT_WELCOME = {
  supermarket: "Hi! Tell me what you'd like to buy (e.g. 'search for apples', 'add 2 apples to cart', 'view my cart', 'place order').",
  reminder: "Hi! What reminder would you like to add, and for when?",
  weather: "Hi! Which place in the world would you like the weather for?",
  qa: "Hi! Ask me any question - I'll check the local documents first, then the web if needed.",
};

const AGENT_TITLES = {
  supermarket: "🛒 Supermarket Agent",
  reminder: "📅 Reminder Agent",
  weather: "☀️ Weather Agent",
  qa: "❓ Q&A Agent",
};

let currentAgent = null;
let storeItems = [];
let storeCart = [];
let activeCategory = "All";
let lastInvoiceData = null;

const mainMenuEl = document.getElementById("main-menu");
const chatViewEl = document.getElementById("chat-view");
const menuOptionsEl = document.getElementById("menu-options");
const chatWindowEl = document.getElementById("chat-window");
const chatInputEl = document.getElementById("chat-input");
const agentTitleEl = document.getElementById("agent-title");

const storeViewEl = document.getElementById("store-view");
const storeCategoriesEl = document.getElementById("store-categories");
const storeGridEl = document.getElementById("store-grid");
const cartBarEl = document.getElementById("cart-bar");
const cartSummaryEl = document.getElementById("cart-summary");
const orderModalEl = document.getElementById("order-modal");
const orderAddressEl = document.getElementById("order-address");
const orderErrorEl = document.getElementById("order-error");
const orderSuccessModalEl = document.getElementById("order-success-modal");

async function loadMenu() {
  const res = await fetch("/api/menu");
  const data = await res.json();
  menuOptionsEl.innerHTML = "";
  data.options.forEach((opt) => {
    const btn = document.createElement("button");
    btn.textContent = opt.label;
    btn.onclick = () => openAgent(opt.key);
    menuOptionsEl.appendChild(btn);
  });
}

function openAgent(agentKey) {
  currentAgent = agentKey;
  mainMenuEl.classList.add("hidden");

  if (agentKey === "supermarket") {
    chatViewEl.classList.add("hidden");
    storeViewEl.classList.remove("hidden");
    openStore();
    return;
  }

  agentTitleEl.textContent = AGENT_TITLES[agentKey];
  chatWindowEl.innerHTML = "";
  addMessage("bot", AGENT_WELCOME[agentKey]);
  storeViewEl.classList.add("hidden");
  cartBarEl.classList.add("hidden");
  chatViewEl.classList.remove("hidden");
  chatInputEl.focus();
}

function backToMainMenu() {
  fetch("/api/reset", { method: "POST" });
  currentAgent = null;
  chatViewEl.classList.add("hidden");
  storeViewEl.classList.add("hidden");
  cartBarEl.classList.add("hidden");
  orderModalEl.classList.add("hidden");
  orderSuccessModalEl.classList.add("hidden");
  mainMenuEl.classList.remove("hidden");
}

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  chatWindowEl.appendChild(div);
  chatWindowEl.scrollTop = chatWindowEl.scrollHeight;
}

async function sendMessage() {
  const text = chatInputEl.value.trim();
  if (!text || !currentAgent) return;
  addMessage("user", text);
  chatInputEl.value = "";

  const thinkingDiv = document.createElement("div");
  thinkingDiv.className = "msg bot";
  thinkingDiv.textContent = "...";
  chatWindowEl.appendChild(thinkingDiv);
  chatWindowEl.scrollTop = chatWindowEl.scrollHeight;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agent: currentAgent, message: text }),
    });
    const data = await res.json();
    thinkingDiv.remove();
    if (data.error) {
      addMessage("bot", "Error: " + data.error);
    } else {
      addMessage(data.blocked ? "blocked" : "bot", data.reply);
    }
  } catch (e) {
    thinkingDiv.remove();
    addMessage("bot", "Network error: " + e.message);
  }
}

// --- Supermarket storefront ---

async function openStore() {
  activeCategory = "All";
  const [menuRes, cartRes] = await Promise.all([
    fetch("/api/supermarket/menu"),
    fetch("/api/supermarket/cart"),
  ]);
  const menuData = await menuRes.json();
  const cartData = await cartRes.json();
  storeItems = menuData.items;
  storeCart = cartData.cart;
  renderCategories();
  renderGrid();
  updateCartBar(cartData.total);
}

function renderCategories() {
  const categories = ["All", ...new Set(storeItems.map((i) => i.category))];
  storeCategoriesEl.innerHTML = "";
  categories.forEach((cat) => {
    const btn = document.createElement("button");
    btn.textContent = cat;
    if (cat === activeCategory) btn.classList.add("active");
    btn.onclick = () => {
      activeCategory = cat;
      renderCategories();
      renderGrid();
    };
    storeCategoriesEl.appendChild(btn);
  });
}

function cartQtyFor(itemId) {
  const entry = storeCart.find((c) => c.id === itemId);
  return entry ? entry.quantity : 0;
}

function renderGrid() {
  const items = activeCategory === "All"
    ? storeItems
    : storeItems.filter((i) => i.category === activeCategory);

  storeGridEl.innerHTML = "";
  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "product-card";

    const qty = cartQtyFor(item.id);
    card.innerHTML = `
      <div class="product-emoji">${item.emoji}</div>
      <div class="product-name">${item.name}</div>
      <div class="product-price">$${item.price.toFixed(2)} / ${item.unit}</div>
    `;

    if (qty > 0) {
      const qtyRow = document.createElement("div");
      qtyRow.className = "product-qty";
      qtyRow.innerHTML = `
        <button data-action="dec">−</button>
        <span>${qty}</span>
        <button data-action="inc">+</button>
      `;
      qtyRow.querySelector('[data-action="dec"]').onclick = () => changeQty(item.id, -1);
      qtyRow.querySelector('[data-action="inc"]').onclick = () => changeQty(item.id, 1);
      card.appendChild(qtyRow);
    } else {
      const addBtn = document.createElement("button");
      addBtn.className = "product-add-btn";
      addBtn.textContent = "+ Add";
      addBtn.onclick = () => changeQty(item.id, 1);
      card.appendChild(addBtn);
    }

    storeGridEl.appendChild(card);
  });
}

async function changeQty(itemId, delta) {
  if (delta > 0) {
    const res = await fetch("/api/supermarket/cart/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: itemId, quantity: 1 }),
    });
    const data = await res.json();
    storeCart = data.cart;
    updateCartBar(data.total);
  } else {
    const current = cartQtyFor(itemId);
    if (current <= 1) {
      const res = await fetch("/api/supermarket/cart/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_id: itemId }),
      });
      const data = await res.json();
      storeCart = data.cart;
      updateCartBar(data.total);
    } else {
      // Simplest correct way to decrement by 1: remove then re-add quantity-1.
      await fetch("/api/supermarket/cart/remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_id: itemId }),
      });
      const res = await fetch("/api/supermarket/cart/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_id: itemId, quantity: current - 1 }),
      });
      const data = await res.json();
      storeCart = data.cart;
      updateCartBar(data.total);
    }
  }
  renderGrid();
}

function updateCartBar(total) {
  const itemCount = storeCart.reduce((sum, c) => sum + c.quantity, 0);
  if (itemCount === 0) {
    cartBarEl.classList.add("hidden");
    return;
  }
  cartBarEl.classList.remove("hidden");
  cartSummaryEl.textContent = `${itemCount} item${itemCount === 1 ? "" : "s"} · $${total.toFixed(2)}`;
}

function openOrderModal() {
  orderErrorEl.classList.add("hidden");
  orderAddressEl.value = "";
  orderModalEl.classList.remove("hidden");
}

function closeOrderModal() {
  orderModalEl.classList.add("hidden");
}

function renderCalendarResult(text) {
  const calendarEl = document.getElementById("order-success-calendar");
  const urlMatch = text.match(/https?:\/\/\S+/);

  if (urlMatch) {
    const label = text.slice(0, urlMatch.index).trim();
    calendarEl.innerHTML = "";
    calendarEl.append("📅 " + label + " ");
    const link = document.createElement("a");
    link.href = urlMatch[0];
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "View in Google Calendar";
    calendarEl.appendChild(link);
  } else {
    calendarEl.textContent = "📅 " + text;
  }
}

async function downloadInvoicePdf() {
  if (!lastInvoiceData) return;
  const btn = document.getElementById("download-invoice-btn");
  const originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Preparing…";

  try {
    const res = await fetch("/api/supermarket/invoice/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(lastInvoiceData),
    });
    if (!res.ok) throw new Error("Could not generate PDF.");

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `invoice_${lastInvoiceData.order_id}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  } catch (e) {
    alert("Download failed: " + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
}

function renderInvoice(data) {
  lastInvoiceData = data;
  document.getElementById("invoice-order-id").textContent = `Order #${data.order_id}`;
  document.getElementById("invoice-date").textContent = new Date(data.placed_at).toLocaleString();
  document.getElementById("invoice-address").textContent = `Deliver to: ${data.address}`;
  renderCalendarResult(data.calendar_result);

  const rowsEl = document.getElementById("invoice-rows");
  rowsEl.innerHTML = "";
  data.items.forEach((item) => {
    const tr = document.createElement("tr");
    const subtotal = item.price * item.quantity;
    tr.innerHTML = `
      <td>${item.name}</td>
      <td>${item.quantity}</td>
      <td>$${item.price.toFixed(2)}</td>
      <td>$${subtotal.toFixed(2)}</td>
    `;
    rowsEl.appendChild(tr);
  });
  document.getElementById("invoice-total").textContent = `$${data.total.toFixed(2)}`;
}

async function submitOrder() {
  const address = orderAddressEl.value.trim();

  try {
    const res = await fetch("/api/supermarket/order", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ address }),
    });
    const data = await res.json();

    if (!res.ok) {
      orderErrorEl.textContent = data.error || "Could not place order.";
      orderErrorEl.classList.remove("hidden");
      return;
    }

    closeOrderModal();
    storeCart = [];
    updateCartBar(0);
    renderGrid();

    renderInvoice(data);
    orderSuccessModalEl.classList.remove("hidden");
  } catch (e) {
    orderErrorEl.textContent = "Network error: " + e.message;
    orderErrorEl.classList.remove("hidden");
  }
}

document.getElementById("main-menu-btn").onclick = backToMainMenu;
document.getElementById("store-main-menu-btn").onclick = backToMainMenu;
document.getElementById("send-btn").onclick = sendMessage;
document.getElementById("place-order-btn").onclick = openOrderModal;
document.getElementById("order-cancel-btn").onclick = closeOrderModal;
document.getElementById("order-confirm-btn").onclick = submitOrder;
document.getElementById("order-success-close-btn").onclick = () => {
  orderSuccessModalEl.classList.add("hidden");
};
document.getElementById("download-invoice-btn").onclick = downloadInvoicePdf;
chatInputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});

loadMenu();
