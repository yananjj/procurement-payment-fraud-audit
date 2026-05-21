# Limitations

## Synthetic data

The data is generated synthetically. It does not contain real procurement records, real vendors, real agencies, or verified fraud outcomes. This makes the prototype safe and reproducible, but it also limits external validity.

## Simulated target label

The fraud-risk label is created from a known synthetic risk function. As a result, the model is partly learning the assumptions embedded in the data generator. Good model performance does not mean the method would work on real audit data.

## Simplified procurement process

The prototype simplifies many aspects of procurement and payment management. It does not represent full contract lifecycles, supplier ownership structures, collusion networks, budget rules, legal exceptions, or manual audit notes.

## No production deployment controls

The repository does not include production controls such as:

- access control
- model monitoring
- data lineage tracking
- appeal or review workflow
- human audit decision logging
- governance approval process

## Risk of misuse

Fraud-risk scoring can be harmful if treated as proof of wrongdoing. This prototype should only be used for research and learning. It should not be used to make real allegations, blacklist suppliers, or automate enforcement decisions.

## Future work

Possible future improvements include:

- testing with ethically usable public procurement data
- adding temporal validation across fiscal periods
- evaluating subgroup performance across agencies and categories
- adding interpretable explanations for flagged records
- incorporating network indicators such as vendor-agency concentration
- designing human-in-the-loop audit review processes
