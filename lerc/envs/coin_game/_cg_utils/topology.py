class GossipTopology:
    """Fixed symmetric paired reputation topology."""

    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.adjacency = self._build_paired_adjacency()

    def _build_paired_adjacency(self):
        adjacency = {}
        for agent_idx in range(self.num_agents):
            if agent_idx % 2 == 0:
                adjacency[agent_idx] = [(agent_idx + 1) % self.num_agents]
            else:
                adjacency[agent_idx] = [agent_idx - 1]
        return adjacency

    def get_recipients(self, agent_idx):
        """Return list of recipient indices for agent_idx."""
        return self.adjacency[agent_idx]
