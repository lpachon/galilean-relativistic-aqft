# Build the manuscripts and rerun the supporting code.
#   make pdf    compile every manuscript (latexmk, REVTeX 4.1) into papers/*/build/
#   make code   rerun every script of SUPPORT.md; the recorded outputs are overwritten in place,
#               so `git diff` shows whether anything changed (some scripts take minutes)
#   make sums   check the files against SHA256SUMS

PAPERS := $(wildcard papers/*/*.tex)
RUNS := $(sort $(wildcard papers/*/code/run.sh papers/*/code/*/run.sh))

.PHONY: pdf code sums clean

pdf:
	@for t in $(PAPERS); do \
	  d=$$(dirname $$t); echo "== $$t"; \
	  (cd $$d && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build $$(basename $$t) > /dev/null) \
	  || exit 1; \
	done

code:
	@for r in $(RUNS); do echo "== $$r"; sh $$r || exit 1; done

sums:
	shasum -a 256 -c SHA256SUMS

clean:
	rm -rf papers/*/build
