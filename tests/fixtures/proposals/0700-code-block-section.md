# Fenced Code Block Section

* Proposal: [SE-0700](0700-code-block-section.md)
* Authors: [Someone](https://github.com/example)
* Review Manager: [Someone Else](https://github.com/example)
* Status: **Implemented (Swift 6.0)**

## Detailed design

Padding text before the code block so the section is long enough to force
a split near the boundary of the fenced block below, exercising the
fence-safety check in the chunker. Padding text before the code block so
the section is long enough to force a split near the boundary of the
fenced block below, exercising the fence-safety check in the chunker.

```swift
func example() {
    let value = 1
    print(value)
}
```

Trailing prose after the code block, so the fence sits in the middle of
the section rather than at its edge.
