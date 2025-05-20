```mermaid
flowchart TB
    subgraph External["External Factors"]
        TIME["Time Patterns<br>Peak/Off-peak<br>Day/Week"]
        EVENTS["Events & Weather"]
    end

    subgraph User["User Decision Making"]
        WTP["Willingness to Pay"]
        BEHAVIOR["Travel Behavior<br>Route/Mode Choice"]
        VALUE["Value of Time"]
        PURPOSE["Purpose of the trip"]
        HIST_INFO["Historic Information"]
        USER_HIST["User History"]
        INCOME["Income Level"]
        AGE["Age"]
        GENDER["Gender"]
        OCCUPATION["Occupation"]
    end

    subgraph Road["Road System"]
        CAPACITY["Road Capacity"]
        FLOW["Traffic Flow"]
        CONGEST["Congestion Level"]
    end

    subgraph Economic["Economic System"]
        COST["Alternative Costs<br>Public Transport"]
        ELASTICITY["Price Elasticity"]
    end

    subgraph Impact["System Impact"]
        EMISSION["Emissions & Fuel"]
        EFFICIENCY["Traffic Efficiency"]
    end

    subgraph RL["RL System"]
        AGENT["RL Agent"]
        STATE["State:<br>Time, Congestion<br>Current Price"]
        ACTION["Action:<br>Price Adjustment"]
        REWARD["Reward:<br>Efficiency & Emissions"]
    end

    IND_PRICE["Individual Pricing"]

    %% Key Relationships
    TIME --> |Influences| BEHAVIOR
    EVENTS --> |Affects| BEHAVIOR

    WTP --> |Determines| BEHAVIOR
    VALUE --> |Affects| WTP
    PURPOSE --> |Affects| WTP
    COST --> |Influences| WTP
    HIST_INFO --> |Influences| BEHAVIOR
    USER_HIST --> |Influences| BEHAVIOR
    INCOME --> |Affects| WTP
    AGE --> |Affects| WTP
    GENDER --> |Affects| WTP
    OCCUPATION --> |Affects| WTP

    BEHAVIOR --> |Creates| FLOW
    CAPACITY --> |Limits| FLOW
    FLOW --> |Determines| CONGEST

    WTP --> |Influences| IND_PRICE
    USER_HIST --> |Influences| IND_PRICE
    CONGEST --> |Influences| IND_PRICE
    ELASTICITY --> |Moderates| IND_PRICE

    CONGEST --> |Produces| EMISSION
    CONGEST --> |Affects| EFFICIENCY

    %% RL System Connections
    STATE --> AGENT
    AGENT --> ACTION
    ACTION --> IND_PRICE
    EFFICIENCY --> REWARD
    EMISSION --> REWARD
    REWARD --> AGENT

    %% Important Feedback Loops
    CONGEST --> STATE
    IND_PRICE --> STATE
    TIME --> STATE

style External fill:#f9f9f9,stroke:#666
style User fill:#e6f3ff,stroke:#666
style Road fill:#fff2e6,stroke:#666
style Economic fill:#e6ffe6,stroke:#666
style Impact fill:#ffe6e6,stroke:#666
style RL fill:#f0e6ff,stroke:#666
```