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
});
