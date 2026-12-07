"""A simulated budget ledger with explicit transaction preconditions."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from math import isfinite
from typing import Any

from tool_use_aug.synth.envs.schema import tool_doc
from tool_use_aug.synth.envs.v3_common import archive_record, load_state

_CENT = Decimal("0.01")
_DEFAULT: dict[str, Any] = {
    "accounts": {
        "ACC01": {"name": "Design reserve", "currency": "USD", "balance": 260.0, "frozen": True},
        "ACC02": {"name": "Printing float", "currency": "EUR", "balance": 90.0, "frozen": False},
    },
    "rate_to_usd": {"USD": "1", "EUR": "1.10", "GBP": "1.25"},
    "transactions": {},
    "next_transaction_num": 501,
}


def _round_money(value: Decimal) -> float:
    return float(value.quantize(_CENT, rounding=ROUND_HALF_UP))


class LedgerCalcAPI:
    """Handle deterministic arithmetic, account controls, and expense records."""

    def __init__(self) -> None:
        self.accounts: dict[str, dict[str, Any]] = {}
        self.rate_to_usd: dict[str, str] = {}
        self.transactions: dict[str, dict[str, Any]] = {}
        self.next_transaction_num: int = 1

    def _load_scenario(self, initial_config: dict[str, Any], long_context: bool = False) -> None:
        state = load_state(_DEFAULT, initial_config)
        self.accounts, self.rate_to_usd = state["accounts"], state["rate_to_usd"]
        self.transactions, self.next_transaction_num = state["transactions"], state["next_transaction_num"]
        if long_context:
            for idx in range(state.get("rich_context_records", 70)):
                row = archive_record(
                    idx,
                    ("transport", "print order", "site hire", "storage"),
                    "Match the supplier slip to the archived line at month-end.",
                )
                self.transactions.setdefault(
                    f"LDGARCH{idx:04d}",
                    {
                        "kind": "expense",
                        "account_id": f"CLOSED{idx % 4}",
                        "amount": 20.0 + idx * 1.25,
                        "category": "Historical adjustments",
                        **row,
                    },
                )

    def _record(self, fields: dict[str, Any]) -> dict[str, Any]:
        transaction_id = f"LDG{self.next_transaction_num}"
        while transaction_id in self.transactions:
            self.next_transaction_num += 1
            transaction_id = f"LDG{self.next_transaction_num}"
        self.next_transaction_num += 1
        self.transactions[transaction_id] = fields
        return {"transaction_id": transaction_id, **fields}

    def _set_frozen(self, account_id: str, frozen: bool) -> dict[str, Any]:
        if account_id not in self.accounts:
            return {"error": "Unknown ledger account."}
        self.accounts[account_id]["frozen"] = frozen
        return self.ledger_get_account(account_id)

    def ledger_list_accounts(self) -> dict[str, Any]:
        """List budget accounts with balances, currency, and frozen status.

        Returns:
            Result containing accounts, or a structured error.
        """
        return {"accounts": [{"account_id": key, **value} for key, value in sorted(self.accounts.items())]}

    def ledger_get_account(self, account_id: str) -> dict[str, Any]:
        """Read the current fields of one budget account.

        Args:
            account_id: Budget account ID from the account list.

        Returns:
            Result containing account id, name, currency, balance, frozen, or a structured error.
        """
        account = self.accounts.get(account_id)
        return {"account_id": account_id, **account} if account is not None else {"error": "Unknown ledger account."}

    def ledger_list_rates(self) -> dict[str, Any]:
        """Return the simulator's fixed currency rates to USD.

        Returns:
            Result containing rate to usd, or a structured error.
        """
        return {"rate_to_usd": dict(sorted(self.rate_to_usd.items()))}

    def ledger_convert(self, amount: float, source_currency: str, target_currency: str) -> dict[str, Any]:
        """Convert a nonnegative amount at the configured fixed FX rates.

        Args:
            amount: Amount in source units or the selected account currency.
            source_currency: Currency code of the amount to convert.
            target_currency: Currency code to convert into.

        Returns:
            Result containing amount, currency, or a structured error.
        """
        if not isfinite(amount) or amount < 0 or {source_currency, target_currency} - self.rate_to_usd.keys():
            return {"error": "A finite nonnegative amount and two supported currencies are required."}
        result = (
            Decimal(str(amount))
            * Decimal(self.rate_to_usd[source_currency])
            / Decimal(self.rate_to_usd[target_currency])
        )
        return {"amount": _round_money(result), "currency": target_currency}

    def ledger_fee(self, amount: float, percent: float) -> dict[str, Any]:
        """Compute a percentage fee and the inclusive total, rounded to cents.

        Args:
            amount: Amount in source units or the selected account currency.
            percent: Percentage from 0 to 100.

        Returns:
            Result containing fee, total, or a structured error.
        """
        if not isfinite(amount) or not isfinite(percent) or amount < 0 or not 0 <= percent <= 100:
            return {"error": "Supply a finite nonnegative amount and a percentage between 0 and 100."}
        base = Decimal(str(amount))
        fee = _round_money(base * Decimal(str(percent)) / 100)
        return {"fee": fee, "total": _round_money(base + Decimal(str(fee)))}

    def ledger_tax(self, amount: float, percent: float) -> dict[str, Any]:
        """Compute a percentage tax and the gross total, rounded to cents.

        Args:
            amount: Amount in source units or the selected account currency.
            percent: Percentage from 0 to 100.

        Returns:
            Result containing tax, total, or a structured error.
        """
        result = self.ledger_fee(amount, percent)
        return result if "error" in result else {"tax": result["fee"], "total": result["total"]}

    def ledger_freeze(self, account_id: str) -> dict[str, Any]:
        """Freeze an account against transfers and expenses.

        Args:
            account_id: Budget account ID from the account list.

        Returns:
            Result containing account id, frozen, or a structured error.
        """
        return self._set_frozen(account_id, True)

    def ledger_unfreeze(self, account_id: str) -> dict[str, Any]:
        """Re-enable transfers and expenses for a frozen account.

        Args:
            account_id: Budget account ID from the account list.

        Returns:
            Result containing account id, frozen, or a structured error.
        """
        return self._set_frozen(account_id, False)

    def ledger_transfer(self, source_id: str, destination_id: str, amount: float) -> dict[str, Any]:
        """Transfer a positive source-currency amount and apply configured FX if needed.

        Args:
            source_id: Account ID to debit.
            destination_id: Account ID to credit.
            amount: Amount in source units or the selected account currency.

        Returns:
            Result containing transaction id, amount, credited, or a structured error.
        """
        source, destination = self.accounts.get(source_id), self.accounts.get(destination_id)
        if source is None or destination is None or source_id == destination_id:
            return {"error": "Choose two distinct existing budget accounts."}
        if source["frozen"] or destination["frozen"]:
            return {"error": "Unfreeze both accounts before transferring funds."}
        if not isfinite(amount) or amount < 0.01 or amount > source["balance"]:
            return {"error": "A positive transfer within the available balance is required."}
        conversion = self.ledger_convert(amount, source["currency"], destination["currency"])
        if "error" in conversion:
            return conversion
        amount = _round_money(Decimal(str(amount)))
        source["balance"] = _round_money(Decimal(str(source["balance"])) - Decimal(str(amount)))
        destination["balance"] = _round_money(Decimal(str(destination["balance"])) + Decimal(str(conversion["amount"])))
        return self._record(
            {
                "kind": "transfer",
                "source_id": source_id,
                "destination_id": destination_id,
                "amount": amount,
                "credited": conversion["amount"],
                "category": "Transfer",
            }
        )

    def ledger_expense(self, account_id: str, amount: float, memo: str) -> dict[str, Any]:
        """Post a positive expense on an unfrozen account with sufficient balance.

        Args:
            account_id: Budget account ID from the account list.
            amount: Amount in source units or the selected account currency.
            memo: Exact expense description.

        Returns:
            Result containing transaction id, amount, category, or a structured error.
        """
        account = self.accounts.get(account_id)
        if account is None or account["frozen"]:
            return {"error": "Choose an existing unfrozen account before posting an expense."}
        if not memo.strip() or not isfinite(amount) or not 0.01 <= amount <= account["balance"]:
            return {"error": "Supply an expense memo and an amount within the available balance."}
        amount = _round_money(Decimal(str(amount)))
        account["balance"] = _round_money(Decimal(str(account["balance"])) - Decimal(str(amount)))
        return self._record(
            {"kind": "expense", "account_id": account_id, "amount": amount, "memo": memo, "category": "Uncategorized"}
        )

    def ledger_categorize(self, transaction_id: str, category: str) -> dict[str, Any]:
        """Assign an expense to a named reporting category.

        Args:
            transaction_id: Ledger transaction identifier.
            category: Reporting category name.

        Returns:
            Result containing transaction id, category, or a structured error.
        """
        entry = self.transactions.get(transaction_id)
        if entry is None or entry["kind"] != "expense" or not category.strip():
            return {"error": "An existing expense and a nonempty category are required."}
        entry["category"] = category
        return {"transaction_id": transaction_id, **entry}

    def ledger_audit(self, keyword: str = "") -> dict[str, Any]:
        """List transaction records whose memo or archived title contains the keyword.

        Args:
            keyword: Case-insensitive substring filter, or empty for all.

        Returns:
            Result containing transactions, or a structured error.
        """
        needle = keyword.casefold()
        return {
            "transactions": [
                {"transaction_id": key, **row}
                for key, row in sorted(self.transactions.items())
                if needle in row.get("memo", "").casefold() or needle in row.get("title", "").casefold()
            ]
        }


FUNC_DOCS = [
    tool_doc(
        "ledger_list_accounts",
        "List budget accounts with balances, currency, and frozen status.",
        {},
        {"accounts": ("array", "Accounts.")},
    ),
    tool_doc(
        "ledger_get_account",
        "Read the current fields of one budget account.",
        {"account_id": ("string", "Budget account ID from the account list.")},
        {
            "account_id": ("string", "Account id."),
            "name": ("string", "Display name."),
            "currency": ("string", "Currency."),
            "balance": ("float", "Balance."),
            "frozen": ("boolean", "Whether account transactions are blocked."),
        },
    ),
    tool_doc(
        "ledger_list_rates",
        "Return the simulator's fixed currency rates to USD.",
        {},
        {"rate_to_usd": ("dict", "Rate to usd.")},
    ),
    tool_doc(
        "ledger_convert",
        "Convert a nonnegative amount at the configured fixed FX rates.",
        {
            "amount": ("float", "Amount in source units or the selected account currency."),
            "source_currency": ("string", "Currency code of the amount to convert."),
            "target_currency": ("string", "Currency code to convert into."),
        },
        {"amount": ("float", "Amount in currency units."), "currency": ("string", "Currency.")},
    ),
    tool_doc(
        "ledger_fee",
        "Compute a percentage fee and the inclusive total, rounded to cents.",
        {
            "amount": ("float", "Amount in source units or the selected account currency."),
            "percent": ("float", "Percentage from 0 to 100."),
        },
        {"fee": ("float", "Fee."), "total": ("float", "Calculated total.")},
    ),
    tool_doc(
        "ledger_tax",
        "Compute a percentage tax and the gross total, rounded to cents.",
        {
            "amount": ("float", "Amount in source units or the selected account currency."),
            "percent": ("float", "Percentage from 0 to 100."),
        },
        {"tax": ("float", "Tax."), "total": ("float", "Calculated total.")},
    ),
    tool_doc(
        "ledger_freeze",
        "Freeze an account against transfers and expenses.",
        {"account_id": ("string", "Budget account ID from the account list.")},
        {"account_id": ("string", "Account id."), "frozen": ("boolean", "Whether account transactions are blocked.")},
    ),
    tool_doc(
        "ledger_unfreeze",
        "Re-enable transfers and expenses for a frozen account.",
        {"account_id": ("string", "Budget account ID from the account list.")},
        {"account_id": ("string", "Account id."), "frozen": ("boolean", "Whether account transactions are blocked.")},
    ),
    tool_doc(
        "ledger_transfer",
        "Transfer a positive source-currency amount and apply configured FX if needed.",
        {
            "source_id": ("string", "Account ID to debit."),
            "destination_id": ("string", "Account ID to credit."),
            "amount": ("float", "Amount in source units or the selected account currency."),
        },
        {
            "transaction_id": ("string", "Transaction id."),
            "amount": ("float", "Amount in currency units."),
            "credited": ("float", "Amount credited in destination currency."),
        },
    ),
    tool_doc(
        "ledger_expense",
        "Post a positive expense on an unfrozen account with sufficient balance.",
        {
            "account_id": ("string", "Budget account ID from the account list."),
            "amount": ("float", "Amount in source units or the selected account currency."),
            "memo": ("string", "Exact expense description."),
        },
        {
            "transaction_id": ("string", "Transaction id."),
            "amount": ("float", "Amount in currency units."),
            "category": ("string", "Category."),
        },
    ),
    tool_doc(
        "ledger_categorize",
        "Assign an expense to a named reporting category.",
        {
            "transaction_id": ("string", "Ledger transaction identifier."),
            "category": ("string", "Reporting category name."),
        },
        {"transaction_id": ("string", "Transaction id."), "category": ("string", "Category.")},
    ),
    tool_doc(
        "ledger_audit",
        "List transaction records whose memo or archived title contains the keyword.",
        {"keyword": ("string", "Case-insensitive substring filter, or empty for all.")},
        {"transactions": ("array", "Transactions.")},
        defaults={"keyword": ""},
    ),
]
