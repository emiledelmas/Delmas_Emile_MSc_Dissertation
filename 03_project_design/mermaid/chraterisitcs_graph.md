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
    end

    subgraph Road["Road System"]
        CAPACITY["Road Capacity"]
        FLOW["Traffic Flow"]
        CONGEST["Congestion Level"]
    end

    subgraph Economic["Economic System"]
        DYN_PRICE["Dynamic Pricing"]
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

    %% Key Relationships
    TIME --> |Influences| BEHAVIOR
    EVENTS --> |Affects| BEHAVIOR

    WTP --> |Determines| BEHAVIOR
    VALUE --> |Affects| WTP
    PURPOSE --> |Affects| WTP
    COST --> |Influences| WTP

    BEHAVIOR --> |Creates| FLOW
    CAPACITY --> |Limits| FLOW
    FLOW --> |Determines| CONGEST

    DYN_PRICE --> |Shapes| BEHAVIOR
    ELASTICITY --> |Moderates| DYN_PRICE

    CONGEST --> |Produces| EMISSION
    CONGEST --> |Affects| EFFICIENCY

    %% RL System Connections
    STATE --> AGENT
    AGENT --> ACTION
    ACTION --> DYN_PRICE
    EFFICIENCY --> REWARD
    EMISSION --> REWARD
    REWARD --> AGENT

    %% Important Feedback Loops
    CONGEST --> STATE
    DYN_PRICE --> STATE
    TIME --> STATE

style External fill:#f9f9f9,stroke:#666
style User fill:#e6f3ff,stroke:#666
style Road fill:#fff2e6,stroke:#666
style Economic fill:#e6ffe6,stroke:#666
style Impact fill:#ffe6e6,stroke:#666
style RL fill:#f0e6ff,stroke:#666
```