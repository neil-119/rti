import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/svelte';
import ModelPicker from './ModelPicker.svelte';

describe('ModelPicker.svelte', () => {
  it('disables download button for future models', async () => {
    render(ModelPicker, { props: { id: 'test-model', kind: 'video', label: 'Test Label' } });
    
    // Select the model that has future-download state ('video-quality')
    const select = screen.getByRole('combobox');
    await fireEvent.change(select, { target: { value: 'video-quality' } });
    
    const button = screen.getByRole('button', { name: /Download \(Future Feature\)/i });
    expect(button).toBeDisabled();
    expect(button.title).toBe('Future feature');
  });

  it('displays prototyping badge and distortion warning subtitle for Wan 2.1 (1.3B)', async () => {
    render(ModelPicker, { props: { id: 'test-wan', kind: 'video', label: 'Video Model' } });

    const select = screen.getByRole('combobox');
    await fireEvent.change(select, { target: { value: 'wan-2.1' } });

    const prototypingBadges = screen.getAllByText(/Prototyping/i);
    expect(prototypingBadges.length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Wan 2.1 1.3B often produces distorted videos or duplicate objects/i)).toBeInTheDocument();
  });

  it('displays studio quality tier and 14B subtitle for Wan 2.1 (14B)', async () => {
    render(ModelPicker, { props: { id: 'test-wan-14b', kind: 'video', label: 'Video Model' } });

    const select = screen.getByRole('combobox');
    await fireEvent.change(select, { target: { value: 'wan-2.1-quality' } });

    const qualityBadges = screen.getAllByText(/Studio Quality/i);
    expect(qualityBadges.length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Full 14B parameter spatio-temporal attention/i)).toBeInTheDocument();
  });
});
