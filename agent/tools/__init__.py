"""Lookups the agent can make over the per-proposal table.

The table (agent.tools.table) holds one row per proposal with the header facts
retrieval cannot rank: status, Swift version, authors, review managers,
related proposals and sections. It is written by ingest.build_index in the
same run as the chunks and refused at load if it describes other chunks.
"""
