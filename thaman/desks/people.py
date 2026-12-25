"""The made-up people behind the roles. A store has a manager of its own."""

from thaman.contract.desk import Role

STORE_MANAGERS = (
    "Priya Nair",
    "Khalid Mansoor",
    "Elena Petrova",
    "Joseph Mwangi",
    "Hessa Al Balooshi",
    "Rajesh Iyer",
    "Mariam Yousuf",
    "Daniel Okoro",
    "Fatima Zahid",
    "Carlos Mendez",
    "Noura Al Ketbi",
    "Imran Qureshi",
    "Sofia Rahman",
    "Yusuf Demir",
    "Anjali Menon",
    "Tariq Aziz",
    "Grace Santos",
    "Hamad Al Shamsi",
    "Leila Farouk",
    "Vikram Shetty",
)
PEOPLE: dict[Role, str] = {"analyst": "Layla Haddad", "manager": "Omar Siddiqui", "viewer": "Sara Lind"}
SYSTEM = "Thaman"  # in the log, for what nobody did by hand


def name_of(role: Role, store_id: int | None) -> str:
    return STORE_MANAGERS[(store_id or 1) - 1] if role == "store" else PEOPLE[role]
