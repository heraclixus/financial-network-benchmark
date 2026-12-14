import numpy as np

from benchmark.datasets.elliptic import Elliptic
from benchmark.datasets.elliptic_as_of import blocks, states, whole_life

NAMES = (
    ["num_txs_as_sender", "num_txs_as receiver", "first_block_appeared_in", "last_block_appeared_in", "lifetime_in_blocks", "total_txs", "first_sent_block", "first_received_block", "num_timesteps_appeared_in"]
    + [f"{k}_{s}" for k in ("btc_transacted", "btc_sent", "btc_received", "fees", "fees_as_share", "blocks_btwn_txs", "blocks_btwn_input_txs", "blocks_btwn_output_txs") for s in ("total", "min", "max", "mean", "median")]
    + ["num_addr_transacted_multiple"]
    + [f"transacted_w_address_{s}" for s in ("total", "min", "max", "mean", "median")]
)


def graph(pays, gets, step, block, n):
    """pays, gets: (address, transaction) pairs."""
    pays, gets, step, block = (np.array(v) for v in (pays, gets, step, block))
    x = np.zeros((n, len(NAMES)), np.float32)
    for i in range(n):
        mine = block[np.r_[pays[pays[:, 0] == i, 1], gets[gets[:, 0] == i, 1]]]
        if len(mine):
            x[i, NAMES.index("first_block_appeared_in")], x[i, NAMES.index("last_block_appeared_in")] = mine.min(), mine.max()
    none = np.full(n, -1)
    t = len(step)
    return Elliptic(
        tx_y=np.zeros(t, int), tx_step=step, tx_x=np.zeros((t, 1)), tx_links=np.zeros((2, 0), int), tx_entity=np.full(t, -1),
        tx_money={"paid": np.arange(1.0, t + 1) + 0.5, "received": np.arange(1.0, t + 1), "fee": np.full(t, 0.5)},
        source=none, payer=np.zeros(n, int), entity=np.arange(n), x=x, names=NAMES, pays=tuple(pays.T), gets=tuple(gets.T),
    )


def random_lists(seed, n=40, t=120):
    rng = np.random.default_rng(seed)
    pays = np.unique(np.column_stack([rng.integers(0, n, 3 * t), rng.integers(0, t, 3 * t)]), axis=0)
    gets = np.unique(np.column_stack([rng.integers(0, n, 4 * t), rng.integers(0, t, 4 * t)]), axis=0)
    step = np.sort(rng.integers(1, 7, t))
    return pays, gets, step, 1000 * step + rng.integers(0, 9, t)


def test_features_by_hand():
    # step 1: 0 pays 1 and 2. step 2: 0 pays 1 and 3, and gets change back
    g = graph([(0, 0), (0, 1)], [(1, 0), (2, 0), (1, 1), (3, 1), (0, 1)], [1, 2], [10, 25], 4)
    keys, x = states(g)
    assert keys.to_numpy().tolist() == [[0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [3, 2]]
    get = lambda row, name: float(x[row, NAMES.index(name)])
    assert (get(0, "total_txs"), get(3, "total_txs")) == (1, 2)
    assert (get(0, "btc_sent_total"), get(3, "btc_sent_total")) == (1.5, 4.0)
    assert get(1, "btc_received_total") == 0.5  # half of 1.0
    assert get(3, "num_txs_as receiver") == 0  # change is not income
    assert (get(0, "lifetime_in_blocks"), get(3, "lifetime_in_blocks"), get(3, "blocks_btwn_input_txs_max")) == (0, 15, 15)
    assert (get(0, "transacted_w_address_total"), get(3, "transacted_w_address_total"), get(3, "transacted_w_address_max")) == (2, 4, 2)
    assert (get(0, "num_addr_transacted_multiple"), get(3, "num_addr_transacted_multiple")) == (0, 1)


def test_later_transactions_do_not_change_earlier_states():
    pays, gets, step, block = random_lists(0)
    cut = 3
    early = lambda pairs: pairs[step[pairs[:, 1]] <= cut]
    full, short = graph(pays, gets, step, block, 40), graph(early(pays), early(gets), step, block, 40)
    # the blocks are recovered with whole-life bounds, so both graphs get the same ones
    for g in (full, short):
        g.x = full.x
    (k, x), (k2, x2) = states(full), states(short)
    keep = (k.step <= cut).to_numpy()
    assert k[keep].to_numpy().tolist() == k2.to_numpy().tolist() and 0 < keep.sum() < len(k)
    assert np.array_equal(x[keep], x2)


def test_last_state_is_the_whole_life():
    g = graph(*random_lists(1), 40)
    keys, x = states(g)
    last = ~keys.a.duplicated(keep="last").to_numpy()
    assert np.allclose(x[last], whole_life(g)[keys.a[last]])


def test_a_transaction_whose_addresses_disagree_gets_the_median_block_of_its_step():
    g = graph([(0, 0), (1, 1), (2, 2)], [(3, 0), (4, 1), (5, 2)], [1, 1, 1], [10, 12, 14], 6)
    g.x[0, NAMES.index("first_block_appeared_in")] = 900
    assert blocks(g).tolist() == [13, 12, 14]
