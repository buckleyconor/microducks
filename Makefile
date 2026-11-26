# MicroDuck Gym prototype — single-node MicroK8s station (decisions D1, D7, D9).
# Registry, image, and station all addressable from one place.

ISAACLAB_SHA      ?= 802b8d5daa12b42c48ee205de506a07b08d412c1
REGISTRY          ?= localhost:32000
IMAGE_TAG         ?= 6.2.0-exp-microduck-$(shell printf '%.7s' $(ISAACLAB_SHA))
IMAGE             := $(REGISTRY)/microduck-gym/isaaclab-microduck:$(IMAGE_TAG)
NS                ?= microduck-gym
K                 := microk8s kubectl
PROFILE           ?= station-full          # station-full = 4096 envs (D6); station-gui = concurrent GUI
ITERATIONS        ?= 500                    # overwritten by calibration results (P3)

.PHONY: registry image station check shell tb train calibrate pvc-drop logs-delete help

help:
	@echo "make registry   deploy/refresh the in-cluster image registry (D7)"
	@echo "make image      build IsaacLab@exp/microduck onto isaac-sim:6.2.0 and push to registry"
	@echo "make station    apply the station pod and wait until Running"
	@echo "make check      run the P0 exit-criteria probe inside the station"
	@echo "make shell      interactive bash in the station"
	@echo "make train      warm-start fine-tune the walker (PROFILE, ITERATIONS)"
	@echo "make calibrate  run the env-count x iterations timing matrix (P3)"
	@echo "make tb         port-forward TensorBoard to :6006"

registry:
	$(K) apply -f k8s/infra/registry.yaml
	@echo "registry: http://$(REGISTRY)/v2/_catalog"

image:
	ISAACLAB_SHA=$(ISAACLAB_SHA) REGISTRY=$(REGISTRY) ./scripts/build-image.sh

station:
	$(K) apply -f k8s/station/station-pod.yaml
	$(K) -n $(NS) wait --for=condition=Ready pod/station --timeout=600s
	@echo "station image: $(IMAGE)"

check:
	bash scripts/station-check.sh | $(K) -n $(NS) exec -i station -- bash -s

shell:
	$(K) -n $(NS) exec -it station -- bash

train:
	$(K) -n $(NS) exec -it station -- bash /data/lab-scripts/train-warm.sh $(PROFILE) $(ITERATIONS)

calibrate:
	$(K) -n $(NS) exec -it station -- bash /data/lab-scripts/calibrate.sh

tb:
	$(K) -n $(NS) port-forward pod/station 6006:6006
