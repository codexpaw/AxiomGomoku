from unittest.mock import patch

import numpy as np
import pytest

from model.feature_encoder import GomokuFeatureEncoder
from training.replay_buffer import ReplayBuffer


def transform(array, index, axes=(0, 1)):
    out = np.rot90(array, index % 4, axes=axes)
    return np.flip(out, axis=axes[1]) if index >= 4 else out


def fixture():
    side = 5
    st = np.zeros((6, side, side), np.float32)
    st[0, 0, 1] = st[1, 2, 3] = 1
    st[2] = 1
    st[3] = 1 - st[:2].sum(axis=0)
    st[4, 3, 1] = .85
    st[5] = 1
    pi = np.zeros((side, side), np.float32)
    pi[4, 0] = 1
    loc = np.zeros_like(pi)
    loc[1, 3] = .5
    own = np.zeros((side, side, 4), np.float32)
    own[1, 2] = [1, -.5, .5, -1]
    return st, pi, loc, own


def put(buf, state, pi, loc, own, value, *, full):
    buf._insert_sample(state, pi, value, own[:, :, -1], full, 5,
                       next_shape_loc=loc, next_shape_mask=1,
                       future_ownership=own.reshape(-1,4), policy_valid=True,
                       moves_left=.2, search_value=-.3)


def test_exact_orientation_is_archive_identity_and_preserves_credit(tmp_path):
    buf = ReplayBuffer(80)
    st, pi, loc, own = fixture()
    rotated = (transform(st,3,(1,2)), *(transform(x,3) for x in (pi,loc,own)))
    old_key = GomokuFeatureEncoder.state_hash(st)
    rotated_key = GomokuFeatureEncoder.state_hash(rotated[0])
    assert old_key != rotated_key
    live_changed = st.copy()
    live_changed[4, 3, 1] = .65
    assert old_key != GomokuFeatureEncoder.state_hash(live_changed)
    put(buf, st, pi, loc, own, 1., full=False)
    put(buf, *rotated, -1., full=True)
    assert buf.pool_sizes() == (1,1)
    assert buf.total_merged == 0
    p = tmp_path / "v6.pt"
    buf.save_to_disk(p)
    restored = ReplayBuffer(80)
    assert restored.load_from_disk(p) == 2
    assert restored.hash_to_slot == buf.hash_to_slot
    put(restored, st, pi, loc, own, 1., full=True)
    assert restored.total_merged == 1
    assert restored.pool_sizes() == (2,0)
    assert set(restored.hash_to_slot) == {old_key, rotated_key}
    np.testing.assert_array_equal(restored.full_buffer[0]["wdl"], [0,0,1])
    np.testing.assert_array_equal(restored.full_buffer[1]["wdl"], [1,0,0])


@pytest.mark.parametrize("k", range(8))
def test_d4_batch_transform_keeps_all_spatial_targets_aligned(k):
    st, pi, loc, own = fixture()
    buf = ReplayBuffer(80)
    put(buf, st, pi, loc, own, 1., full=True)
    with patch("training.replay_buffer.random.randint", return_value=k):
        batch = buf.sample_packed_batch(1)
    np.testing.assert_allclose(batch["board_features"], transform(st,k,(1,2)).reshape(6,-1).T)
    np.testing.assert_array_equal(batch["target_policies_packed"], transform(pi,k).reshape(-1))
    np.testing.assert_array_equal(batch["target_next_shape_locs_packed"], transform(loc,k).reshape(-1))
    np.testing.assert_array_equal(batch["target_future_ownerships_packed"], transform(own,k).reshape(-1,4))
    np.testing.assert_array_equal(batch["target_ownerships_packed"], transform(own[:,:,3],k).reshape(-1))
    np.testing.assert_array_equal(batch["target_values"], [[1.]])
    np.testing.assert_array_equal(batch["target_wdl"], [[1,0,0]])
    np.testing.assert_array_equal(batch["target_next_shape_masks"], [1.])
    np.testing.assert_allclose(batch["target_aux"], [[.2,-.3]])
