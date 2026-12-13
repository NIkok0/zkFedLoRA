//go:build zkfed_compact && zkfed_width64 && zkfed_sequence8 && zkfed_bridge_sponge && zkfed_pack_bridge_trace && zkfed_reuse_statement && zkfed_packed_statement && (zkfed_rank4 || zkfed_rank5 || zkfed_rank8) && !zkfed_layout && !zkfed_split9 && !zkfed_joint9

package main

// Pin the protocol at build time. Unsupported compact layouts fail to build.
const compactProjection = true
