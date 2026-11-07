import { browser } from '$app/environment';
import { getApp, getApps, initializeApp } from 'firebase/app';
import {
  getAuth,
  signInWithPopup,
  signInWithEmailAndPassword as firebaseSignInWithEmail,
  createUserWithEmailAndPassword as firebaseSignUp,
  signOut as firebaseSignOut,
  onAuthStateChanged,
  GoogleAuthProvider,
  type User,
} from 'firebase/auth';
import {
  PUBLIC_FIREBASE_API_KEY,
  PUBLIC_FIREBASE_AUTH_DOMAIN,
  PUBLIC_FIREBASE_PROJECT_ID,
  PUBLIC_FIREBASE_STORAGE_BUCKET,
  PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
  PUBLIC_FIREBASE_APP_ID,
} from '$env/static/public';
import { clearSession } from './session.svelte';

const APP_NAME = 'rti-app';

function readFirebaseConfig() {
  const values = [
    PUBLIC_FIREBASE_API_KEY,
    PUBLIC_FIREBASE_AUTH_DOMAIN,
    PUBLIC_FIREBASE_PROJECT_ID,
    PUBLIC_FIREBASE_STORAGE_BUCKET,
    PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
    PUBLIC_FIREBASE_APP_ID,
  ];
  if (values.some((value) => typeof value !== 'string' || value.trim().length === 0)) {
    return null;
  }
  return {
    apiKey: PUBLIC_FIREBASE_API_KEY,
    authDomain: PUBLIC_FIREBASE_AUTH_DOMAIN,
    projectId: PUBLIC_FIREBASE_PROJECT_ID,
    storageBucket: PUBLIC_FIREBASE_STORAGE_BUCKET,
    messagingSenderId: PUBLIC_FIREBASE_MESSAGING_SENDER_ID,
    appId: PUBLIC_FIREBASE_APP_ID,
  };
}

const firebaseConfig = browser ? readFirebaseConfig() : null;

export const authState = $state({
  user: null as User | null,
  initializing: true,
  authError: null as string | null,
});

let authInstance: ReturnType<typeof getAuth> | null = null;

function ensureAuth() {
  if (!browser || !firebaseConfig) return null;
  if (!authInstance) {
    const app = getApps().some((existing) => existing.name === APP_NAME)
      ? getApp(APP_NAME)
      : initializeApp(firebaseConfig, APP_NAME);
    authInstance = getAuth(app);
  }
  return authInstance;
}

if (browser) {
  const auth = ensureAuth();
  if (!auth) {
    authState.initializing = false;
  } else {
    onAuthStateChanged(auth, (nextUser) => {
      authState.user = nextUser;
      authState.initializing = false;
    });
  }
}

function friendlyAuthError(error: unknown): string {
  if (error && typeof error === 'object' && 'code' in error) {
    const code = String((error as { code: unknown }).code);
    switch (code) {
      case 'auth/invalid-credential':
      case 'auth/user-not-found':
      case 'auth/wrong-password':
        return 'Invalid email or password.';
      case 'auth/invalid-email':
        return 'Enter a valid email address.';
      case 'auth/user-disabled':
        return 'This account has been disabled.';
      case 'auth/popup-closed-by-user':
        return 'The sign-in popup was closed before finishing.';
      case 'auth/popup-blocked':
        return 'The sign-in popup was blocked by the browser.';
      case 'auth/network-request-failed':
        return 'A network error occurred. Check your connection and try again.';
      case 'auth/operation-not-allowed':
        return 'This sign-in method is not enabled for the project.';
      default:
        return 'Sign-in failed. Please try again.';
    }
  }
  return 'Sign-in failed. Please try again.';
}

export async function loginWithEmailAndPassword(email: string, password: string): Promise<void> {
  const auth = ensureAuth();
  if (!auth) throw new Error('Firebase is not configured in the browser.');
  authState.authError = null;
  try {
    await firebaseSignInWithEmail(auth, email, password);
  } catch (error: unknown) {
    authState.authError = friendlyAuthError(error);
    throw error;
  }
}

export async function signupWithEmailAndPassword(email: string, password: string): Promise<void> {
  const auth = ensureAuth();
  if (!auth) throw new Error('Firebase is not configured in the browser.');
  authState.authError = null;
  try {
    await firebaseSignUp(auth, email, password);
  } catch (error: unknown) {
    authState.authError = friendlyAuthError(error);
    throw error;
  }
}

export async function loginWithGoogle(): Promise<void> {
  const auth = ensureAuth();
  if (!auth) throw new Error('Firebase is not configured in the browser.');
  authState.authError = null;
  try {
    const provider = new GoogleAuthProvider();
    await signInWithPopup(auth, provider);
  } catch (error: any) {
    if (error?.code !== 'auth/popup-closed-by-user') {
      console.error('Google Sign-In Error:', error, error.code, error.message);
      authState.authError = error.message;
    }
    // Don't throw for popup-closed-by-user, as tracking prevention can cause 
    // it to trigger even when authentication actually succeeds in the background.
    if (error?.code !== 'auth/popup-closed-by-user') {
       throw error;
    }
  }
}

export async function logout(): Promise<void> {
  const auth = ensureAuth();
  if (auth) await firebaseSignOut(auth);
  clearSession();
}

export async function getFirebaseIdToken(): Promise<string> {
  const auth = ensureAuth();
  if (!auth) throw new Error('Firebase authentication is required');
  if (!auth.currentUser) throw new Error('Firebase authentication is required');
  return auth.currentUser.getIdToken();
}
