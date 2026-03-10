I want to build a **modular multi-agent AI development system** that runs locally using **Ollama LLMs**. The system will consist of a **hierarchical orchestration architecture** with one persistent orchestrator agent and multiple specialized worker agents.

The design must be **extensible**, so that new agents can be easily added in the future.

All agents must use the **same LLM model** running locally through Ollama.
The model available on my machine is:

* `deepseek-coder-v2:16b`

The system should be implemented **step-by-step**, building the architecture incrementally until a fully functioning autonomous workflow exists.

---

# System Architecture

## 1. Contractor Agent (Orchestrator)

The **Contractor** is the **central orchestrator** and the highest-level persistent agent in the system.

Responsibilities:

* Accept initial **user requirements** from a file
* Coordinate all worker agents
* Manage workflow execution
* Pass outputs from one agent as inputs to another
* Track progress of tasks
* Handle failures and retries
* Maintain system state
* Decide when to re-plan or continue execution

The Contractor must run in a **continuous control loop** where it monitors progress and determines the next step.

The Contractor should also:

* Restart worker agents if they fail or become unresponsive
* Decide when to re-invoke the planner
* Track completion status of all tasks

The Contractor is effectively the **runtime operating system of the agent network**.

---

# Worker Agents

Initially implement the following worker agents:

## 2. Planner Agent

The **Planner** is responsible for translating requirements into a structured technical plan.

Input:

* User requirements
* Current project state (optional)
* Feedback from the Contractor if modifications are needed

Output:

A **detailed implementation plan** including:

* Technical architecture
* Ordered task list
* Checklist of implementation steps
* Dependencies between steps
* Files/modules that need to be created or modified

The plan should be written to a **persistent file**, for example:

```
project_plan.md
```

or

```
checklist.json
```

This checklist will act as the **source of truth for execution**.

---

## 3. Coder Agent

The **Coder Agent** is responsible for implementing the tasks defined in the checklist.

Input:

* Tasks from the Planner checklist
* Relevant code context
* Current repository state

Responsibilities:

* Implement tasks one-by-one
* Generate code
* Modify files
* Create new modules
* Report task completion status back to the Contractor

Output:

* Updated code
* Status of the completed task
* Any errors or blockers encountered

If the coder encounters issues, it must return a **clear explanation** so the Contractor can decide what to do next.

---

# Execution Flow

The system should operate in the following sequence:

### Step 1 — Load Requirements

The Contractor reads the user requirements from a file such as:

```
requirements.txt
```

---

### Step 2 — Planning Phase

The Contractor sends the requirements to the **Planner Agent**.

The Planner generates:

* Architecture plan
* Ordered checklist
* Implementation roadmap

The output is written to disk.

---

### Step 3 — Execution Phase

The Contractor reads the checklist and starts executing tasks.

For each task:

1. Contractor sends task to **Coder Agent**
2. Coder implements the task
3. Coder reports result
4. Contractor marks task complete

---

### Step 4 — Issue Handling

If any of the following occurs:

* Task failure
* Unclear requirements
* Architecture issue
* Missing step

Then the Contractor may:

* Restart the Coder Agent
* Ask the Planner Agent to **revise the plan**
* Update the checklist accordingly

---

# Continuous Execution Loop

The Contractor runs the entire process inside a **continuous orchestration loop**.

Pseudo logic:

```
while system_running:

    monitor progress

    if checklist not complete:
        send next task to coder

    if coder fails:
        restart coder

    if plan requires change:
        invoke planner again

    update system state
```

---

# Infinity Mode (Circuit Breaker)

Introduce a configuration variable:

```
infinity = true | false
```

Behavior:

### If `infinity = false`

When the checklist is completed:

* The system terminates execution
* The program exits cleanly

---

### If `infinity = true`

When all tasks are completed:

The Contractor asks the **Planner Agent** to:

* Analyze the current system
* Suggest improvements
* Add new features
* Identify optimizations
* Expand the roadmap

The Planner then produces a **new extended checklist**, and the execution cycle continues indefinitely.

This effectively creates a **self-improving autonomous development loop**.

The system continues running until **manually interrupted by the user**.

---

# Design Requirements

The implementation must satisfy the following constraints:

### Modular Architecture

Agents must be implemented in a way that allows **new agents to be added easily**, such as:

* Tester Agent
* Reviewer Agent
* DevOps Agent
* Security Agent

Avoid tightly coupling agent logic.

---

### State Management

The system must persist:

* Current checklist
* Completed tasks
* Agent outputs
* System logs

This allows recovery if the system restarts.

---

### Ollama Integration

All agents must call the same model:

```
deepseek-coder-v2:16b
```

through **Ollama API**.

No external LLM APIs should be used.

---

### Fault Tolerance

The Contractor must handle:

* Worker agent crashes
* Timeout responses
* Invalid outputs

The Contractor should be able to **restart worker agents automatically**.

---

# Final User Workflow

In the final system, the user should only need to do the following:

1. Write requirements in a file:

```
requirements.txt
```

2. Start the Contractor program

3. The Contractor automatically:

* Reads requirements
* Creates the plan
* Executes tasks
* Improves the system continuously (if infinity mode is enabled)

---

# Development Approach

Implement the system **incrementally**:

1. Create basic agent framework
2. Implement Contractor orchestration loop
3. Implement Planner agent
4. Implement Coder agent
5. Add task checklist execution
6. Add persistence
7. Add agent restart capability
8. Add infinity mode
9. Improve modularity

---

If possible, structure the project as something like:

```
agents/
    contractor.py
    planner.py
    coder.py

core/
    agent_base.py
    llm_client.py
    task_manager.py

data/
    requirements.txt
    checklist.json
    logs/

main.py
```

---

If helpful, you can also suggest **better architectural patterns for autonomous agent orchestration** while implementing this system.