#!/bin/bash

FLOW_IN="M50_Flows_eval_weekend.csv"

# 2 Run dfrouter on the corrected file
dfrouter -n M50network.net.xml \
         -d M50_detectors_dfrouter.det.xml \
         -f "$FLOW_IN" \
         -o M50_weekend_routes.rou.xml \
         --time-factor 1 \
         --time-step 300 \
         --vtype true \
         --vtype-output dfrouter-vtypes.add.xml \
         --emitters-output M50_weekend_emitters.emi.xml \
         --detectors-poi-output M50_weekend_detectors.poi.xml \
         --keep-unfinished-routes False \
         --departlane best \
         --departpos random_free \
         --arrivalpos max \
         --departspeed max
