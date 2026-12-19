.PHONY: lint format lintFormat lintFormatUncommitted build test train trainAccelerate fixtures clean

build:
	swift build -c release

test:
	swift test

train:
	python3 train/train_dotf.py --corpus RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt --out-dir .

trainAccelerate:
	swift run -c release dotf-trainer --corpus RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt --out-dir . --length-bucketed

fixtures:
	python3 Tools/gen_sjtl_testdata.py
	python3 Tools/gen_pksm_testdata.py

clean:
	swift package clean
	rm -rf .build
	rm -rf train/__pycache__ Tools/__pycache__

format:
	@export LC_ALL=C; swiftformat --swiftversion 6.0 --indent 2 ./

lint:
	@export LC_ALL=C; \
	echo "Running SwiftLint on tracked Swift files..."; \
	files="$$(git ls-files -- '*.swift' ':!Build/**' ':!Packages/Build/**' ':!Packages/**/.build/')"; \
	if [ -z "$$files" ]; then \
		echo "No Swift files tracked by git."; \
	else \
		printf '%s\n' "$$files" | tr '\n' '\0' | \
		xargs -0 swiftlint lint --fix --autocorrect --config .swiftlint.yml --; \
	fi

lintFormat: lint format

lintFormatUncommitted:
	@export LC_ALL=C; \
	echo "Running SwiftFormat & SwiftLint on uncommitted tracked Swift files..."; \
	files="$$(git diff --name-only HEAD -- '*.swift' ':!Build/**' ':!Packages/Build/**' ':!Packages/**/.build/' | while IFS= read -r f; do [ -f "$$f" ] && printf '%s\n' "$$f"; done)"; \
	if [ -z "$$files" ]; then \
		echo "No uncommitted Swift files tracked by git."; \
	else \
		printf '%s\n' "$$files" | tr '\n' '\0' | xargs -0 swiftlint lint --fix --autocorrect --config .swiftlint.yml --; \
		printf '%s\n' "$$files" | tr '\n' '\0' | xargs -0 swiftformat --swiftversion 6.0 --indent 2; \
	fi
