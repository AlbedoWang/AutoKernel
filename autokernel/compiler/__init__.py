"""Compile traced tensor regions into scheduled block programs and physical plans.

frontend.Region exposes the e-graph alternatives and the layout contract of a cut.
pipeline selects the search and scheduling passes for a region. Coarsening and
spatial search produce candidates in Block IR. lower maps a BlockProgram to a
TaskGraph, and cost.ScheduledGraph assigns transport groups and queue priorities.
The region passes return ScheduledProgram values with their selection scores.

physical derives rank-local storage, views, communication and issue order from
the selected task graph and schedule. Only the runtime binds device resources.
artifacts encodes the intermediate program and schedule for offline replay.
"""
