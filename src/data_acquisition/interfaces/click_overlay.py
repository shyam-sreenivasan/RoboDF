"""Display-only click history and short radial pulses."""
import time

import pygame


class ClickOverlay:
    DURATION = 0.65
    CORRECT = (25, 55, 170)
    INCORRECT = (230, 45, 45)

    def __init__(self):
        self.enabled = True
        self.history = None
        self.layer = None
        self.pulses = []
        self.font = None

    def reset(self, size):
        self.history = pygame.Surface(size, pygame.SRCALPHA)
        self.layer = pygame.Surface(size, pygame.SRCALPHA)
        self.pulses.clear()

    def toggle(self):
        self.enabled = not self.enabled

    def record(self, interaction):
        result = interaction.task_result
        if not result.attempted:
            return
        pos = tuple(round(v) for v in interaction.current_state.cursor_pos)
        color = self.CORRECT if result.success else self.INCORRECT
        pygame.draw.circle(self.history, (*color, 125), pos, 4)
        pygame.draw.circle(self.history, (*color, 175), pos, 2)
        if self.enabled:
            self.pulses.append((pos, color, time.monotonic()))

    def draw(self, surface):
        now = time.monotonic()
        self.pulses = [p for p in self.pulses if now - p[2] < self.DURATION]
        if not self.enabled or self.history is None:
            return
        surface.blit(self.history, (0, 0))
        self.layer.fill((0, 0, 0, 0))
        for pos, color, started in self.pulses:
            progress = min(1.0, (now - started) / self.DURATION)
            radius = round(5 + 23 * progress)
            alpha = round(210 * (1 - progress) ** 1.5)
            pygame.draw.circle(self.layer, (*color, alpha // 4), pos, radius)
            pygame.draw.circle(self.layer, (*color, alpha), pos, radius, 2)
        surface.blit(self.layer, (0, 0))

    def draw_hint(self, surface):
        if self.font is None:
            self.font = pygame.font.Font(None, 19)
        label = self.font.render(
            f"F2: Click effects {'ON' if self.enabled else 'OFF'}", True, (220, 220, 220)
        )
        rect = label.get_rect(topleft=(6, 6))
        pygame.draw.rect(surface, (25, 25, 25), rect.inflate(8, 4))
        surface.blit(label, rect)
