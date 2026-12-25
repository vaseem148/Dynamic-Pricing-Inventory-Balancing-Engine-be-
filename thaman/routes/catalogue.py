"""Stores, products and the calendar."""

from django.http import HttpRequest
from ninja import Router

from thaman.contract.catalogue import CalendarPage, Catalogue, ProductList, ProductPage
from thaman.contract.common import ProblemDocument
from thaman.desks import events, goods
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["catalogue"])


@router.get("/catalogue", response={200: Catalogue, REFUSED: ProblemDocument}, operation_id="catalogue")
def catalogue(request: HttpRequest) -> Catalogue:
    """Everything that does not change during a visit: stores, clusters, categories, groups."""
    return goods.everything()


@router.get("/products", response={200: ProductList, REFUSED: ProblemDocument}, operation_id="products")
def products(request: HttpRequest) -> ProductList:
    """All products with their prices, sales and how strongly buyers react."""
    return goods.listed(current(request).desk)


@router.get(
    "/products/{int:product_id}",
    response={200: ProductPage, REFUSED: ProblemDocument},
    operation_id="product",
)
def product(request: HttpRequest, product_id: int) -> ProductPage:
    """One product: two years of prices and sales, its stores, its rivals and its neighbours."""
    return goods.page(current(request).desk, product_id)


@router.get("/calendar", response={200: CalendarPage, REFUSED: ProblemDocument}, operation_id="calendar")
def calendar(request: HttpRequest) -> CalendarPage:
    """Ramadan, Eid, the shopping festivals and the rest, and what each of them does to sales."""
    return events.page(current(request).desk)
