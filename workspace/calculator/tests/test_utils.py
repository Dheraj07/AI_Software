from calculator.utils import (
    add,
    calculate_discount,
    multiply,
    divide,
    subtract,
)


def test_add():
    assert add(2, 3) == 5


def test_discount():
    assert calculate_discount(100, 10) == 90


def test_multiply():
    assert multiply(4, 5) == 20


def test_divide():
    assert divide(10, 2) == 5


def test_divide_by_zero():
    try:
        divide(10, 0)
        assert False
    except ValueError:
        assert True


def test_subtract_positive():
    assert subtract(5, 3) == 2


def test_subtract_negative():
    assert subtract(3, 5) == -2


def test_subtract_zero():
    assert subtract(4, 4) == 0