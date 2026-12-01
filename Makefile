# MicroDuck Gym prototype — single-node MicroK8s station (decisions D1, D7, D9).
# Registry, image, and station all addressable from one place.

ISAACLAB_SHA      ?= 802b8d5daa12b42c48ee205de506a07b08d412c1
REGISTRY          ?= localhost:32000
# Read the image reference from the station manifest (single source of truth, same as
# scripts/build-image.sh) so `make image` and `make station` can never disagree.
STATION_MANIFEST  ?= k8s/station/station-pod.yaml
IMAGE             := $(shell grep -oE 'image: [^ ]*isaaclab-microduck:[^ ]+' $(STATION_MANIFEST) | awk '{print $$2}' | sort -u)
NS                ?= microduck-gym
K                 := microk8s kubectl
PROFILE           ?= station-full          # station-full = 4096 envs (D6); station-gui = concurrent GUI
ITERATIONS        ?= 500                    # overwritten by calibration results (P3)

.PHONY: registry image station corridor corridor-task corridor-eval corridor-train check shell tb services svc-check offline-check mirror train calibrate lint mempool backup help knob-check course-score house

help:
	@echo "make registry   deploy/refresh the in-cluster image registry (D7)"
	@echo "make image      build IsaacLab@exp/microduck onto isaac-sim:6.2.0 and push to registry"
	@echo "make station    apply the station pod and wait until Running"
	@echo "make check      run the P0 exit-criteria probe inside the station"
	@echo "make participant-block  a participant's block: pinned recipe warm from the preload, then score it"
	@echo "make shell      interactive bash in the station"
	@echo "make train      warm-start fine-tune the walker (PROFILE, ITERATIONS)"
	@echo "make calibrate  run the env-count x iterations timing matrix (P3)"
	@echo "make tb         port-forward TensorBoard to :6006 (one session, dev only)"
	@echo "make services   deploy TensorBoard + Ingress so every station's curves are viewable (P4)"
	@echo "make svc-check  P4 exit criteria: route serves run data, GPU returns after delete"
	@echo "make offline-check  R4: prove play + train work with egress cut (~9 min)"
	@echo "make mirror       (re)build the offline asset mirror inside the station (needs egress)"
	@echo "make corridor-eval  score a checkpoint on one fixed lane (CKPT, ENVS, SECS, SEED)"
	@echo "make corridor-task  corridor task check: validator + pod bytes + registration (no GPU)"
	@echo "make corridor-train  train the lane policy (PROFILE, ITERS, FIXED=1 to score one course)"
	@echo "make corridor   passability validator selftest — the rule designer and sim share (host, ~1 s)"
	@echo "make mempool    GO/NO-GO probe: can CUDA allocate inside a graph capture? (run after any GPU change)"
	@echo "make backup     refresh /srv/microduck/backup (repo bundle, pinned checkout, PVC data, cluster state)"

registry:
	$(K) apply -f k8s/infra/registry.yaml
	@echo "registry: http://$(REGISTRY)/v2/_catalog"

image:
	ISAACLAB_SHA=$(ISAACLAB_SHA) STATION_MANIFEST=$(STATION_MANIFEST) ./scripts/build-image.sh

station:
	$(K) apply -f k8s/station/station-pod.yaml
	$(K) -n $(NS) rollout status deploy/station --timeout=900s
	@echo "station image: $(IMAGE)"

check:
	$(K) -n $(NS) exec deploy/station -- bash /data/lab-scripts/station-check.sh

shell:
	$(K) -n $(NS) exec -it deploy/station -- bash

train:
	@echo "  NOTE: no CKPT means training FROM SCRATCH (~0 arrivals at an event budget). Participants want"
	@echo "  'make participant-block', which pins the warm start, the command band and the reward shape."
	$(K) -n $(NS) exec -it deploy/station -- bash /data/lab-scripts/train-warm.sh $(PROFILE) $(ITERATIONS)

calibrate:
	$(K) -n $(NS) exec -it deploy/station -- bash /data/lab-scripts/calibrate.sh

# Forwarded the *station* before, which only served 6006 if someone had hand-started tensorboard
# inside the pod — otherwise it forwarded a port nobody was listening on and looked like success.
# Now points at the real backend.
# Second papercut, found on a post-reboot preflight: tensorboard runs with --path_prefix=/tensorboard,
# so http://localhost:6006/ answers 404 with 9 bytes and every operator reads that as an outage.
# Print the URL that actually works.
tb:
	@echo "  serving http://localhost:6006/tensorboard/   (root / answers 404 by design: --path_prefix)"
	$(K) -n $(NS) port-forward svc/tensorboard 6006:6006

# P4. Image reference is injected from the station manifest (see scripts/deploy-services.sh) so the
# viewer can never ask for a tag that does not exist -- the drift that once caused ErrImagePull.
services:
	./scripts/deploy-services.sh

svc-check:
	./scripts/services-check.sh

# Rebuild/audit the 21 MB asset mirror. Needs egress, so run it before the venue wifi does not.
mirror:
	$(K) -n $(NS) exec deploy/station -- bash /data/lab-scripts/fetch-mirror.sh

# R4. Cuts the station's egress with a NetworkPolicy, PROVES it is cut, then plays and trains.
# Control-probing first is the whole point: a blocking rule that silently does nothing would otherwise
# report "offline run succeeded" for a run that was online the whole time.
offline-check:
	./scripts/offline-check.sh

# The gate that stopped P1/P3: MicroDuck's mjwarp backend allocates during CUDA graph capture.
# ~60 s, and it uses the lab's own torch+warp rather than a wheel that may not even run on
# Blackwell (the local torch 2.9.0+cu126 image cannot: "no kernel image is available").
mempool:
	./scripts/check-mempool.sh

backup:
	./scripts/backup.sh

# Cheap guard that already earned its keep: an unquoted multi-line comment inside
# fetch-assets.sh reached the pod as shell syntax and only failed at run time, minutes
# later, inside the container.
corridor-eval: ## score a checkpoint on one fixed lane: arrivals, crashes, median time (CKPT=path|auto)
	@./scripts/corridor-eval.sh "$${CKPT:-auto}" $${ENVS:-32} $${SECS:-180} $${SEED:-7}

corridor-task: ## corridor task check: validator, pod bytes, registration, progress sanity (no GPU)
	@./scripts/corridor-check.sh

watch: ## Watch the frozen house policy run a course (COURSE=... NUM_ENVS=1|2 -- more tiles means a tiny duck)
	@CKPT="$$(./scripts/house-current.sh)"; \
	[ -n "$$CKPT" ] || { echo "no house policy: run ./scripts/freeze-house.sh first"; exit 2; }; \
	echo "watching with $$CKPT"; \
	COURSE="$(COURSE)" CKPT="$$CKPT" NUM_ENVS="$${NUM_ENVS:-2}" RUNSECONDS="$${RUNSECONDS:-120}" ./scripts/gui-play.sh

gui-play: ## watch a policy run the lane in the Isaac Sim viewport, local X (CKPT=auto COURSE=path)
	@CKPT="$${CKPT:-}" COURSE="$${COURSE:-}" NUM_ENVS=$${ENVS:-2} RUNSECONDS=$${SECS:-240} ./scripts/gui-play.sh

gui-proof: ## GUI evidence on this box: window maps, pixels change, still alive at 180s
	@./scripts/gui-proof.sh

gui-course: ## open the course editor in the viewport (OPEN=course.json SAVE=… MINUTES=25)
	@OPEN="$${OPEN:-}" SAVE="$${SAVE:-/data/lab/courses/untitled.json}" MINUTES=$${MINUTES:-25} ./scripts/gui-course.sh

task-sync: ## assert the pod's tasks/ matches this repo (a stale mount trains yesterday's physics)
	@./scripts/task-sync-check.sh

knob-check: ## assert CORRIDOR_* knobs actually reach the pod (a dropped knob looks like a working run)
	@./scripts/knob-forward-check.sh

house: ## show, freeze, or roll back the house policy every course is graded against
	@./scripts/freeze-house.sh $(if $(USE),--use $(USE),$(if $(CKPT),$(CKPT),--show)) $(if $(ITERS),--iters $(ITERS)) $(if $(MOUNT),--mount $(MOUNT)) $(if $(NOTE),--note "$(NOTE)")

participant-block: ## a participant's block: fine-tune the preload with the pinned recipe, then score it (ITERS=240 COURSE=path)
	@COURSE="$(COURSE)" SEED="$(SEED)" ./scripts/participant-block.sh $(if $(ITERS),$(ITERS),240)

course-score: ## score one participant course: legality preview, rollout, and a number to rank on
	@./scripts/course-score.sh "$(WHO)" $(if $(COURSE),$(COURSE),--seed-derived) $(if $(BLOCK),--block $(BLOCK))

results: ## show the results table the event claims rest on (PVC /data/lab/results.csv; no `column` in the image)
	@$(K) -n $(NS) exec deploy/station -- bash -lc 'cat /data/lab/results.csv' 2>/dev/null | grep -v Defaulted

course-study: ## how many props a 5x1.2 lane can hold before it stops being driveable (CPU, no GPU)
	@./scripts/course-difficulty-study.py $${COUNT:-120}

arrival-curve: ## the measured clearance law: validator margin -> arrived/crashed, with 95% half-widths
	@./scripts/arrival-curve.py $(if $(BLOCK),--block '$(BLOCK)')

mirror-github: ## publish a scrubbed mirror of HEAD to GitHub (internal identifiers replaced in every blob, force-push by design)
	@./scripts/push-github-mirror.sh

bundle: ## export everything another machine needs to run these ducks (OUT=/tmp/microduck-bundle)
	@./scripts/export-for-portable-deploy.sh --out $(or $(OUT),/tmp/microduck-bundle) --verify

p5-dryrun: ## event-day preflight, one command (add GPU=1 for a scored rollout, SERVICES=1 to test GPU handback)
	@GPU="$${GPU:-0}" SERVICES="$${SERVICES:-0}" bash -c \
	  'set --; [ "$$GPU" = 1 ] && set -- "$$@" --gpu; [ "$$SERVICES" = 1 ] && set -- "$$@" --services; \
	   ./scripts/p5-dryrun.sh "$$@"'

corridor-train: ## train the corridor policy (PROFILE=station-gui ITERS=100 FIXED=0)
	@PROFILE=$${PROFILE:-station-gui} ITERS=$${ITERS:-100} FIXED=$${FIXED:-0} bash -c \
	  'CORRIDOR_FIXED=$$FIXED ./scripts/corridor-train.sh "$$PROFILE" "$$ITERS"'

corridor:  ## passability validator selftest (host, no GPU, ~1 s) — the rule the designer and the sim share
	@cd tasks && python3 -m microduck_gym.corridor selftest

lint:
	@rc=0; for f in scripts/*.sh; do bash -n "$$f" || { echo "SYNTAX: $$f"; rc=1; }; done; \
	 python3 -c "import yaml,sys,glob; [list(yaml.safe_load_all(open(p))) for p in glob.glob('k8s/**/*.yaml', recursive=True)]" \
	   || { echo "YAML: bad manifest"; rc=1; }; \
	 python3 -m py_compile tasks/microduck_gym/*.py || { echo "SYNTAX: tasks/"; rc=1; }; \
	 (cd tasks && python3 -m microduck_gym.corridor selftest >/dev/null) || { echo "corridor validator selftest FAILED"; rc=1; }; \
	 [ $$rc -eq 0 ] && echo "lint: scripts + manifests + corridor validator OK" || exit $$rc

duck-width: ## measure the duck's collision envelope from the staged asset (CPU, no GPU)
	@timeout 60 microk8s kubectl -n microduck-gym exec -i deploy/station -- bash -lc \
	  'cat > /tmp/duck-width.py && /opt/isaaclab-venv/bin/python /tmp/duck-width.py \
	   /data/lab/asset-mirror/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck/microduck_allcollisions_backlash.usd' \
	  < scripts/duck-width.py 2>&1 | grep -v "^Defaulted"
