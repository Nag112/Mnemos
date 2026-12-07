from mnemos.sparse import sparse_dot


def test_rare_token_outranks_a_near_miss():
    query = "ZX-4491-Q"
    exact = "Order part ZX-4491-Q for the left bracket."
    near = "Order a part for the left bracket on the shelf."
    assert sparse_dot(query, exact) > sparse_dot(query, near)
    assert sparse_dot(query, near) == 0
