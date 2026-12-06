# Reconstruction samples: the 21:23 exam of 6 December 2026 (checkpoint step 172,352)

How produced: no model pass. The pages are the first 64 held-out pages a language of
`data/stack_v2/eval_v2.npz` (the model never trained on them). The wrong positions are the error record
of the measurement made at 21:52 that night on that checkpoint (`scripts/codec_v2_error_anatomy.py`,
`--limit 64`). Printed by the same tool from the stored record:

    uv run python scripts/codec_v2_error_anatomy.py --from-errors <folder>/errors.jsonl --pages 64 --show 3 --lines 24

Reading a page: it is shown as it came out of the model. At a wrong token: `{what came out | what went in}`.
A token that holds a line break shows it as `\n`. A line longer than 110 characters is cut with ` ...`.

What the 64 pages a language showed at that checkpoint:

1. Pages that came out exact: C 11, Rust 3, Python 0. All are tables of data (bitmap bytes, constant
   arrays), none is logic.
2. In pages of logic the skeleton is right: indentation, keywords, brackets, punctuation, and the words
   of comments. What breaks is the identifier that belongs to that one repository: `mlxsw_`, `tl.visualize`,
   `df.EntityId`, `assert_orchestration_state_equals`.
3. A rare name is replaced by a common token of the same shape: a run of asterisks, `_yaml`,
   `initializes`, `operands`. The model has no representation for the name and writes its nearest neighbour.
4. Pages with one wrong token in 1,024 exist in all three languages (Python page 1, C page 44, Rust page 13).

The printout follows, unedited.


--- python page 1: 1 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
.cost.maxnorm_regularizer(1.0)(network.all_params[2])
    # cost = cost + tl.cost.lo_regularizer(0.0001)(network.all_params[0]) + tl.cost.lo_regularizer(0.0001)(net ...
    # cost = cost + tl.cost.maxnorm_o_regularizer(0.001)(network.all_params[0]) + tl.cost.maxnorm_o_regularize ...

    params = network.all_params
    # train
    n_epoch = 100
    batch_size = 128
    learning_rate = 0.0001
    print_freq = 5
    train_op = tf.train.AdamOptimizer(learning_rate, beta1=0.9, beta2=0.999,
                                epsilon=1e-08, use_locking=False).minimize(cost)

    tl.layers.initialize_global_variables(sess)

    network.print_params()
    network.print_layers()

    print('   learning_rate: %f' % learning_rate)
    print('   batch_size: %d' % batch_size)

    for epoch in range(n_epoch):
        start_time = time.time()
        for X_train_a, y_train_a in tl.iterate.minibatches(X_train, y_train,
   ... 46 more lines

--- python page 8: 19 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
from azure.durable_functions.models.ReplaySchema import ReplaySchema
from .orchestrator_test_utils \
    import assert_or{asticsearch | chest}ration_state_equals, assert_results_are_equal, get_or{.reverse | ches ...
            get_entity_state_result, assert_entity_state_equals
from tests.test_utils.ContextBuilder import ContextBuilder
from tests.test_utils{_yaml | .Entity}ContextBuilder import EntityContextBuilder
from azure.durable_functions.models{ AssertionError | .Or}chestratorState import{!(" |  Orch}estratorState
from azure.durable_functions.models.entities.EntityState import{xbe |  EntityState}, OperationResult
from azure.durable_functions.models.actions.CallEntityAction \
    import CallEntityAction
from azure.durable_functions.models.actions{.await | .Signal}EntityAction \
    import SignalEntityAction
from tests.test_utils.testClasses import{_ALLOC |  Serializable}Class
import azure.durable_functions as df
from typing import Any, Dict, List
import json

def generator_function_call_entity(context):
    outputs = []
   {."]\n |  entityId} = df{_yaml | .Entity}Id("Counter", "myCounter")
    x = yield context.call_entity(entityId, "add", 3)
    
    outputs.append(x)
    return outputs
   ... 124 more lines

--- c page 45: exact, all 1024 tokens ---   as it came out; at a wrong token: {came out | went in}
,254,254,254,254,254,254,254,254,194,160,223,225,160,247,223,224,089,117,224,224,224,224,224,224,254,254,254,2 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,160,224,160,224,160,224,160,095,160,16 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,174,224,161,224,160,224,161,224,118,24 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,194,224,194,224,174,224,194,224,118,24 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,199,224,194,224,194,224,194,224,118,19 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,095,160,194,224,194,224,194,224,118,19 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,160,224,245,224,095,224,095,224

--- c page 44: 1 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
unsigned char frame0000{ Franklin | []={}// border,bg,chars,colors
254,254,
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,25 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,25 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,25 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,224,224,224,224,224,224,224,224,224,22 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,224,224,224,224,224,224,224,224,224,22 ...
254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,254,224,224,224,224,194,224,224,224,224,22 ...
254,254,254,254,254,254,254,254,254,254

--- c page 9: 73 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
_BLOCK_BINDER_TYPE_RED_MARK:
		return{ ******************************** |  mlx}sw_sp_setup_tc_block_qevent_mark({pdev | mlx}sw_sp_port, f);
	default:
		return -EOPNOTSUPP;
	}
}

static int{ ******************************** |  mlx}sw_sp_setup_tc(struct net_device *dev, enum tc_setup_type  ...
			     void *type_data)
{
	struct{ ******************************** |  mlx}sw_sp_port *{_lib | mlx}sw_sp_port = netdev_priv(dev);

	switch (type) {
	case TC_SETUP_BLOCK:
		return{ ******************************** |  mlx}sw_sp_setup_tc_block({pdev | mlx}sw_sp_port, type_data);
	case TC_SETUP_QDISC_RED:
		return{ POST |  mlx}sw_sp_setup_tc_red({/******************************************************************* ...
	case TC_SETUP_QDISC_PRIO:
		return{ ******************************** |  mlx}sw_sp_setup_tc_prio({/************************************** ...
	case TC_SETUP_QDISC_ETS:
		return{ ******************************** |  mlx}sw_sp_setup_tc_ets({dd | mlx}sw_sp_port, type_data);
	case TC_SETUP_QDISC_TBF:
		return{/html |  mlx}sw_sp_setup_tc_tbf({pdev | mlx}sw_sp_port, type_data);
	case TC_SETUP_QDISC_FIFO:
   ... 108 more lines

--- rust page 5: exact, all 1024 tokens ---   as it came out; at a wrong token: {came out | went in}
, 6), (17, 7), (17, 8), (17, 9), (17, 10), (17, 11),
    (18, 2), (18, 3), (18, 4), (18, 5), (18, 6), (18, 7), (18, 8), (18, 9), (18, 10), (18, 11),
    (19, 2), (19, 3), (19, 4), (19, 5), (19, 6), (19, 7), (19, 8), (19, 9), (19, 10), (19, 11),
    (20, 2), (20, 3), (20, 4), (20, 5), (20, 6), (20, 7), (20, 8), (20, 9), (20, 10), (20, 11),
    (21, 2), (21, 3), (21, 4), (21, 5), (21, 6), (21, 7), (21, 8), (21, 9), (21, 10), (21, 11),
];
#[rustfmt::skip]
const SOFT_KEYS: [(u8, u8); SOFT_CELLS] = [
    (13, 2), (13, 3), (13, 4), (13, 5), (13, 6), (13, 7), (13, 8), (13, 9), (13, 10), (13, 11),
    (14, 2), (14, 3), (14, 4), (14, 5), (14, 6), (14, 7), (14, 8), (14, 9), (14, 10), (14, 11),
    (15, 2), (15, 3), (15, 4), (15, 5), (15, 6), (15, 7), (15, 8), (15, 9), (15, 10), (15, 11),
    (16, 2), (16, 3), (16, 4), (16, 5), (16, 6), (16, 7), (16, 8), (16, 9), (16, 10), (16, 11),
    (17, 2), (17, 3), (17, 4), (17, 5), (17, 6), (17, 7), (17, 8), (17, 9), (17, 10), (17, 11),
    (18, 2), (18, 3), (18, 4), (18, 5), (18, 6), (18, 7), (18, 8), (18, 9), (18, 10), (18, 11),
    (19, 2), (19, 3), (19, 4), (19, 5), (19, 6), (19, 7), (19, 8), (19, 9), (19, 10), (19, 11),
    (20, 2), (20, 3), (20, 4), (20, 5), (20, 6), (20, 7), (20, 8), (20, 9), (20, 10), (20, 11),
    (21, 2), (21, 3), (21, 4), (21, 5), (21, 6), (21, 7), (21, 8), (21, 9), (21, 10), (21, 11),
];
#[rustfmt::skip]


--- rust page 13: 1 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
), Card::new(Rank::R7, SUIT)]), // 9
            Hand::new(&[Card::new(Rank::R2, SUIT), Card::new(Rank::R8, SUIT)]), // 10
            Hand::new(&[Card::new(Rank::R2, SUIT), Card::new(Rank::R9, SUIT)]), // 11
            Hand::new(&[Card::new(Rank::R2, SUIT), Card::new(Rank::RT, SUIT)]), // 12
            Hand::new(&[Card::new(Rank::R3, SUIT), Card::new(Rank::RT, SUIT)]), // 13
            Hand::new(&[Card::new(Rank::R4, SUIT), Card::new(Rank::RT, SUIT)]), // 14
            Hand::new(&[Card::new(Rank::R5, SUIT), Card::new(Rank::RT, SUIT)]), // 15
            Hand::new(&[Card::new(Rank::R6, SUIT), Card::new(Rank::RT, SUIT)]), // 16
            Hand::new(&[Card::new(Rank::R7, SUIT), Card::new(Rank::RT, SUIT)]), // 17
            Hand::new(&[Card::new(Rank::R8, SUIT), Card::new(Rank::RT, SUIT)]), // 18
            Hand::new(&[Card::new(Rank::R9, SUIT), Card::new(Rank::RT, SUIT)]), // 19
            Hand::new(&[
                Card::new(Rank::R8, SUIT),
                Card::new(Rank::R2, SUIT),
                Card::new(Rank::RT, SUIT),
            ]), // 20, with 3 cards to avoid soft (9, A) and pair (10, 10)
            Hand::new(&[
                Card::new(Rank::R6, SUIT),
                Card::new(Rank::R6, SUIT),
                Card::new(Rank::R9, SUIT),
            ]), // 21, with 3 cards and no soft{ initializes |  ace}
            // softs
            Hand::new(&[Card::new(Rank::R2, SUIT), Card::new(Rank::RA, SUIT)]), // 13
            Hand::new(&[Card::new(Rank::R3, SUIT), Card::new(Rank::RA, SUIT)]), // 14
   ... 14 more lines

--- rust page 14: 14 of 1024 tokens wrong ---   as it came out; at a wrong token: {came out | went in}
 SUIT), Card::new(Rank::R7, SUIT)]), // 7s
            Hand::new(&[Card::new(Rank::R8, SUIT), Card::new(Rank::R8, SUIT)]), // 8s
            Hand::new(&[Card::new(Rank::R9, SUIT), Card::new(Rank::R9, SUIT)]), // 9s
            Hand::new(&[Card::new(Rank::RT, SUIT), Card::new(Rank::RT, SUIT)]), // 10s
            Hand::new(&[Card::new(Rank::RA, SUIT), Card::new(Rank::RA, SUIT)]), // As
        ];
        for hand in{ operands |  hands}.iter() {
            keys.extend(
                // combine a copy of the hand with each{ validators |  dealer} card
                repeat{.clone | (hand}.clone()).zip(
                    ALL{ints | _RANK}S
                        .iter()
                        // filter out J Q and K (leaving 10) since all worth 10
                        .filter(|r|{ )),\n |  ![}Rank::RJ, Rank::RQ, Rank::RK].contains(r))
                        // turn rank into a card
                        .map(|r| Card::new(*r, SUIT)),
                ),
            );
        }
        assert_eq!(keys.len(), NUM_CELLS);
        keys.into_iter().enumerate().collect()
    }

    #[test]
   ... 85 more lines
