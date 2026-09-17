# Unclosed Fence In Source Markdown

* Proposal: [SE-0496](0496-unclosed-fence.md)
* Authors: [Someone](https://github.com/example)
* Review Manager: [Someone Else](https://github.com/example)
* Status: **Implemented (Swift 6.0)**

## Proposed solution

- Calls through a base class method:
  ```swift
  class C {
    func method() {}
  }
  func a(c: C) {
    c.method()
  }
- Calls through a derived class method:
  ```swift
  class D: C {
    override func method() {}
  }
  func a(c: D) {
    c.method()
  }
  ```

## Alternatives considered

The real swiftlang/swift-evolution corpus has exactly one proposal (SE-0496)
with this exact pattern: two consecutive fenced examples sharing a single
closing fence, a typo in the source markdown itself. There is no closing
fence for the first example above, matching that real case.
