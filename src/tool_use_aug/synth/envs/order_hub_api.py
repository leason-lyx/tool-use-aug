"""Held-out OrderHubAPI environment for e-commerce catalog, cart, promo, and order flows."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from tool_use_aug.synth.envs.long_context import shop_archive

DEFAULT_STATE: dict[str, Any] = {
    "accounts": {
        "CUST10": {"password": "shop123", "balance": 300.0},
    },
    "products": {
        "SKU100": {
            "name": "Mechanical Keyboard",
            "category": "Electronics",
            "price": 85.0,
            "stock": 5,
        },
        "SKU101": {
            "name": "Desk Lamp",
            "category": "Home",
            "price": 32.0,
            "stock": 8,
        },
    },
    "promo_codes": {
        "SAVE10": {"discount_rate": 0.10, "min_subtotal": 50.0},
    },
    "cart": {},
    "applied_promo": None,
    "orders": {},
    "next_order_num": 5001,
    "current_account": None,
}

_API_PREFIX = (
    "This tool belongs to OrderHubAPI, an e-commerce store backend supporting account login, "
    "product search, cart management, promo codes, checkout, and order cancellation. Tool description: "
)

FUNC_DOCS: list[dict[str, Any]] = [
    {
        "name": "shop_login",
        "description": f"{_API_PREFIX}Authenticate a customer account with account ID and password.",
        "parameters": {
            "type": "dict",
            "properties": {
                "account_id": {"type": "string", "description": "Customer account ID (e.g., 'CUST10')."},
                "password": {"type": "string", "description": "Account password."},
            },
            "required": ["account_id", "password"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Whether login succeeded."},
                "balance": {"type": "float", "description": "Current store wallet balance."},
            },
        },
    },
    {
        "name": "shop_get_login_status",
        "description": f"{_API_PREFIX}Check whether a customer account is currently authenticated.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "logged_in": {"type": "boolean", "description": "Authentication status."},
                "account_id": {"type": "string", "description": "Logged-in account ID or null."},
            },
        },
    },
    {
        "name": "search_products",
        "description": f"{_API_PREFIX}Search products by optional keyword, category, and maximum price.",
        "parameters": {
            "type": "dict",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Case-insensitive substring to match product name.",
                    "default": "",
                },
                "category": {
                    "type": "string",
                    "description": "Exact category filter (case-insensitive), or empty for all.",
                    "default": "",
                },
                "max_price": {
                    "type": "float",
                    "description": "Optional upper bound on product price (inclusive).",
                    "default": None,
                },
            },
            "required": [],
        },
        "response": {
            "type": "dict",
            "properties": {"products": {"type": "array", "description": "Matching products."}},
        },
    },
    {
        "name": "get_product_info",
        "description": f"{_API_PREFIX}Fetch price, category, and stock details for a single SKU.",
        "parameters": {
            "type": "dict",
            "properties": {
                "sku": {"type": "string", "description": "Product SKU identifier."},
            },
            "required": ["sku"],
        },
        "response": {
            "type": "dict",
            "properties": {"sku": {"type": "string", "description": "Product metadata."}},
        },
    },
    {
        "name": "add_to_cart",
        "description": f"{_API_PREFIX}Add a quantity of a product SKU to the authenticated user's cart.",
        "parameters": {
            "type": "dict",
            "properties": {
                "sku": {"type": "string", "description": "Product SKU to add."},
                "quantity": {"type": "integer", "description": "Positive quantity to add.", "default": 1},
            },
            "required": ["sku"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "sku": {"type": "string", "description": "Updated SKU."},
                "cart_quantity": {"type": "integer", "description": "Total quantity of this SKU in cart."},
            },
        },
    },
    {
        "name": "remove_from_cart",
        "description": f"{_API_PREFIX}Remove a product SKU completely from the shopping cart.",
        "parameters": {
            "type": "dict",
            "properties": {
                "sku": {"type": "string", "description": "Product SKU to remove from cart."},
            },
            "required": ["sku"],
        },
        "response": {
            "type": "dict",
            "properties": {"status": {"type": "string", "description": "Removal status."}},
        },
    },
    {
        "name": "view_cart",
        "description": f"{_API_PREFIX}Show current cart items, subtotal, applied promo discount, and final total.",
        "parameters": {"type": "dict", "properties": {}, "required": []},
        "response": {
            "type": "dict",
            "properties": {
                "items": {"type": "array", "description": "Cart line items."},
                "subtotal": {"type": "float", "description": "Pre-discount subtotal."},
                "discount": {"type": "float", "description": "Discount amount applied."},
                "total": {"type": "float", "description": "Payable total."},
            },
        },
    },
    {
        "name": "apply_promo_code",
        "description": f"{_API_PREFIX}Apply a promotional discount code to the current shopping cart.",
        "parameters": {
            "type": "dict",
            "properties": {
                "code": {"type": "string", "description": "Promo code string (e.g., 'SAVE10')."},
            },
            "required": ["code"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "applied_promo": {"type": "string", "description": "Applied code."},
                "discount_rate": {"type": "float", "description": "Discount fraction."},
            },
        },
    },
    {
        "name": "place_order",
        "description": f"{_API_PREFIX}Checkout the current cart, deduct stock and wallet balance, and create an order.",
        "parameters": {
            "type": "dict",
            "properties": {
                "shipping_address": {"type": "string", "description": "Destination shipping address."},
            },
            "required": ["shipping_address"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "order_id": {"type": "string", "description": "Created order ID."},
                "total_paid": {"type": "float", "description": "Total amount charged."},
            },
        },
    },
    {
        "name": "get_order_status",
        "description": f"{_API_PREFIX}Inspect the details and status of an order ID.",
        "parameters": {
            "type": "dict",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID (e.g., 'ORD5001')."},
            },
            "required": ["order_id"],
        },
        "response": {
            "type": "dict",
            "properties": {"order_id": {"type": "string", "description": "Order details and status."}},
        },
    },
    {
        "name": "cancel_order",
        "description": f"{_API_PREFIX}Cancel a processing order, restoring inventory and refunding the wallet balance.",
        "parameters": {
            "type": "dict",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to cancel."},
            },
            "required": ["order_id"],
        },
        "response": {
            "type": "dict",
            "properties": {
                "status": {"type": "string", "description": "Cancellation confirmation."},
                "refunded_amount": {"type": "float", "description": "Amount refunded to wallet."},
            },
        },
    },
]


class OrderHubAPI:
    """Stateful e-commerce order simulator compatible with BFCL multi-turn evaluation."""

    def __init__(self) -> None:
        self.accounts: dict[str, dict[str, Any]] = {}
        self.products: dict[str, dict[str, Any]] = {}
        self.promo_codes: dict[str, dict[str, Any]] = {}
        self.cart: dict[str, int] = {}
        self.applied_promo: str | None = None
        self.orders: dict[str, dict[str, Any]] = {}
        self.next_order_num: int = 5001
        self.current_account: str | None = None
        self._api_description = _API_PREFIX

    def _load_scenario(self, scenario: dict[str, Any], long_context: bool = False) -> None:
        """Load store state and optionally inject distractor catalog SKUs."""
        defaults = deepcopy(DEFAULT_STATE)
        self.accounts = deepcopy(scenario.get("accounts", defaults["accounts"]))
        self.products = deepcopy(scenario.get("products", defaults["products"]))
        self.promo_codes = deepcopy(scenario.get("promo_codes", defaults["promo_codes"]))
        self.cart = deepcopy(scenario.get("cart", defaults["cart"]))
        self.applied_promo = scenario.get("applied_promo", defaults["applied_promo"])
        self.orders = deepcopy(scenario.get("orders", defaults["orders"]))
        self.next_order_num = int(scenario.get("next_order_num", defaults["next_order_num"]))
        self.current_account = scenario.get("current_account", defaults["current_account"])
        if long_context and (count := scenario.get("rich_context_records", 0)):
            self.products.update(shop_archive(count))
        elif long_context:
            categories = ("Stationery", "Garden", "Hardware", "Crafts", "TravelGear")
            for idx in range(1, 51):
                sku = f"SKULC{idx:03d}"
                if sku in self.products:
                    continue
                self.products[sku] = {
                    "name": f"Catalog Surplus Item #{idx}",
                    "category": categories[idx % len(categories)],
                    "price": round(12.5 + idx * 1.75, 2),
                    "stock": 4 + (idx % 6),
                }

    def _cart_totals(self) -> tuple[float, float, float]:
        subtotal = round(sum(self.products[sku]["price"] * qty for sku, qty in self.cart.items()), 2)
        discount = 0.0
        if self.applied_promo and self.applied_promo in self.promo_codes:
            promo = self.promo_codes[self.applied_promo]
            if subtotal >= float(promo.get("min_subtotal", 0.0)):
                discount = round(subtotal * float(promo["discount_rate"]), 2)
        total = round(subtotal - discount, 2)
        return subtotal, discount, total

    def shop_login(self, account_id: str, password: str) -> dict[str, Any]:
        """Authenticate a store account."""
        account = self.accounts.get(account_id)
        if account is None or account.get("password") != password:
            return {"error": "Invalid account ID or password."}
        self.current_account = account_id
        return {"logged_in": True, "balance": round(float(account["balance"]), 2)}

    def shop_get_login_status(self) -> dict[str, Any]:
        """Return store login status."""
        return {"logged_in": self.current_account is not None, "account_id": self.current_account}

    def search_products(self, keyword: str = "", category: str = "", max_price: float | None = None) -> dict[str, Any]:
        """Search products in catalog."""
        kw = keyword.strip().lower()
        cat = category.strip().lower()
        matches: list[dict[str, Any]] = []
        for sku in sorted(self.products):
            item = self.products[sku]
            if kw and kw not in item["name"].lower():
                continue
            if cat and item["category"].lower() != cat:
                continue
            if max_price is not None and float(item["price"]) > float(max_price):
                continue
            matches.append({"sku": sku, **item})
        return {"products": matches}

    def get_product_info(self, sku: str) -> dict[str, Any]:
        """Retrieve single product details."""
        item = self.products.get(sku)
        if item is None:
            return {"error": f"SKU '{sku}' not found."}
        return {"sku": sku, **item}

    def add_to_cart(self, sku: str, quantity: int = 1) -> dict[str, Any]:
        """Add items to the cart."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        if quantity <= 0:
            return {"error": "Quantity must be a positive integer."}
        item = self.products.get(sku)
        if item is None:
            return {"error": f"SKU '{sku}' not found."}
        new_qty = self.cart.get(sku, 0) + quantity
        if new_qty > int(item["stock"]):
            return {"error": f"Insufficient stock for '{sku}'. Available: {item['stock']}."}
        self.cart[sku] = new_qty
        return {"sku": sku, "cart_quantity": new_qty}

    def remove_from_cart(self, sku: str) -> dict[str, Any]:
        """Remove a SKU from the cart."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        if sku not in self.cart:
            return {"error": f"SKU '{sku}' is not in the cart."}
        del self.cart[sku]
        return {"status": f"Removed '{sku}' from cart."}

    def view_cart(self) -> dict[str, Any]:
        """Return cart items and totals."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        subtotal, discount, total = self._cart_totals()
        items = [
            {
                "sku": sku,
                "name": self.products[sku]["name"],
                "quantity": self.cart[sku],
                "unit_price": self.products[sku]["price"],
            }
            for sku in sorted(self.cart)
        ]
        return {
            "items": items,
            "applied_promo": self.applied_promo,
            "subtotal": subtotal,
            "discount": discount,
            "total": total,
        }

    def apply_promo_code(self, code: str) -> dict[str, Any]:
        """Apply a promo code to the cart."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        promo = self.promo_codes.get(code)
        if promo is None:
            return {"error": f"Promo code '{code}' is invalid."}
        subtotal = round(sum(self.products[sku]["price"] * qty for sku, qty in self.cart.items()), 2)
        min_subtotal = float(promo.get("min_subtotal", 0.0))
        if subtotal < min_subtotal:
            return {"error": f"Promo code '{code}' requires a minimum subtotal of ${min_subtotal:.2f}."}
        self.applied_promo = code
        return {"applied_promo": code, "discount_rate": float(promo["discount_rate"])}

    def place_order(self, shipping_address: str) -> dict[str, Any]:
        """Checkout cart into a confirmed order."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        if not self.cart:
            return {"error": "Cannot place an order with an empty cart."}
        if not shipping_address.strip():
            return {"error": "Shipping address cannot be empty."}
        for sku, qty in self.cart.items():
            if qty > int(self.products[sku]["stock"]):
                return {"error": f"Insufficient stock for '{sku}'."}
        subtotal, discount, total = self._cart_totals()
        account = self.accounts[self.current_account]
        if float(account["balance"]) < total:
            return {"error": f"Insufficient balance. Required ${total:.2f}, available ${account['balance']:.2f}."}
        for sku, qty in self.cart.items():
            self.products[sku]["stock"] -= qty
        account["balance"] = round(float(account["balance"]) - total, 2)
        order_id = f"ORD{self.next_order_num}"
        self.next_order_num += 1
        self.orders[order_id] = {
            "account_id": self.current_account,
            "items": dict(sorted(self.cart.items())),
            "promo_code": self.applied_promo,
            "subtotal": subtotal,
            "discount": discount,
            "total": total,
            "shipping_address": shipping_address,
            "status": "processing",
        }
        self.cart = {}
        self.applied_promo = None
        return {"order_id": order_id, "total_paid": total}

    def get_order_status(self, order_id: str) -> dict[str, Any]:
        """Inspect an order."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        order = self.orders.get(order_id)
        if order is None or order["account_id"] != self.current_account:
            return {"error": f"Order '{order_id}' not found for current account."}
        return {"order_id": order_id, **order}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        """Cancel a processing order and refund the customer."""
        if self.current_account is None:
            return {"error": "Authentication required. Please log in to OrderHubAPI."}
        order = self.orders.get(order_id)
        if order is None or order["account_id"] != self.current_account:
            return {"error": f"Order '{order_id}' not found for current account."}
        if order["status"] != "processing":
            return {"error": f"Order '{order_id}' cannot be cancelled in status '{order['status']}'."}
        for sku, qty in order["items"].items():
            self.products[sku]["stock"] += qty
        account = self.accounts[self.current_account]
        refund = round(float(order["total"]), 2)
        account["balance"] = round(float(account["balance"]) + refund, 2)
        order["status"] = "cancelled"
        return {"status": f"Cancelled order '{order_id}'.", "refunded_amount": refund}
