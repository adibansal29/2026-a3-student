"""Constraints apply to original features, keeping all transformed views together."""
import numpy as np
import pytest


def test_pairs_cover_every_original_pair_and_all_views_without_higher_order_groups():
    from scripts.grouped_interactions import grouped_interaction_constraints
    groups=grouped_interaction_constraints(4,views=3,order=2)
    assert len(groups)==6 and len({tuple(g) for g in groups})==6
    pairs=set()
    for g in groups:
        original={j%4 for j in g};assert len(original)==2
        assert set(g)=={j+v*4 for j in original for v in range(3)}
        assert g==sorted(g);pairs.add(tuple(sorted(original)))
    assert pairs=={(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)}
    assert groups==grouped_interaction_constraints(4,views=3,order=2)


def test_main_effects_keep_each_original_feature_and_its_views_together():
    from scripts.grouped_interactions import grouped_interaction_constraints
    assert grouped_interaction_constraints(3,views=2,order=1)==[[0,3],[1,4],[2,5]]


@pytest.mark.parametrize('options',[{'width':0},{'width':1,'order':2},{'width':4,'views':0},
                                  {'width':4,'order':3},{'width':4.5}])
def test_invalid_grouped_interactions_are_rejected(options):
    from scripts.grouped_interactions import grouped_interaction_constraints
    with pytest.raises(ValueError):grouped_interaction_constraints(**options)


def test_native_training_never_uses_three_original_feature_groups_on_one_path():
    import lightgbm as lgb
    from scripts.grouped_interactions import grouped_interaction_constraints
    rng=np.random.RandomState(7);raw=rng.normal(size=(240,4)).astype(np.float32)
    X=np.column_stack((raw,raw**3,raw>0)).astype(np.float32)
    y=((raw[:,0]>0).astype(int)+2*(raw[:,1]*raw[:,2]>0)).astype(int)
    params=dict(objective='lambdarank',num_leaves=15,min_data_in_leaf=3,num_threads=1,verbosity=-1,
                interaction_constraints=grouped_interaction_constraints(4,views=3,order=2),seed=0,deterministic=True)
    model=lgb.train(params,lgb.Dataset(X,label=y,group=[20]*12),num_boost_round=8)
    splits=[]
    def visit(node,seen):
        if 'leaf_index' in node:return
        updated=seen|{int(node['split_feature'])%4};assert len(updated)<=2
        splits.append(node['split_feature']);visit(node['left_child'],updated);visit(node['right_child'],updated)
    for tree in model.dump_model()['tree_info']:visit(tree['tree_structure'],set())
    assert splits and np.isfinite(model.predict(X,num_threads=1)).all()
